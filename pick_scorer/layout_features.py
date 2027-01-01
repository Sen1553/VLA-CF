"""Export and sample paired observations for alignment only, in groups of four.

Each group is (original A, original B, exchanged A, exchanged B). Only the
camera/prompt prefix reaches pi0.5. Actions and reference directions stay separate.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np

from .alignment import MAX_DISTRACTORS, validate_distractors
from .cache import FeatureCache
from .common import file_sha256
from .data import PairIndex
from .encoder import Pi05Encoder

SCHEMA = "cf19_layout_features_v1"


def _compatibility(plan, cache):
    e = cache.encoder_metadata
    if (plan["preferences_fingerprint"] != cache.fingerprint or cache.horizon != 5 or
            e.get("discrete_state_input") is not False or
            e.get("model_config", {}).get("discrete_state_input", False) is not False):
        raise ValueError("Expected matching CF19 features without state tokens")


def _parents(index):
    # Reuse a cached prefix only for that exact window, object and scoring text.
    return {(m["window_id"], m["scoring_object_id"], m["scoring_prompt"]): mid
            for mid, m in index.matches.items()}


def _create(handle, cache, ids, binding):
    n = 4 * len(ids)
    context = (cache.context_length, cache.context_dim)
    handle.attrs.update(schema=SCHEMA, binding=binding, completed=0, run_status="in_progress")
    text = h5py.string_dtype("utf-8")
    handle.create_dataset("window_ids", data=np.asarray(ids, dtype=text))
    handle.create_dataset("targets", (n,), dtype=text)
    handle.create_dataset("prompts", (n,), dtype=text)
    handle.create_dataset("distractor_ids", (n, MAX_DISTRACTORS), dtype=text)
    handle.create_dataset("context", (n,) + context, dtype=np.float16, compression="lzf",
                          chunks=(1,) + context, fletcher32=True)
    for key, dim, dtype in (("context_mask", (context[0],), bool), ("state", (8,), np.float32),
                            ("actions", (5, 7), np.float32), ("gradient_target", (5, 2), np.float32),
                            ("gradient_distractors", (MAX_DISTRACTORS, 5, 2), np.float32),
                            ("gradient_distractor_mask", (MAX_DISTRACTORS,), bool)):
        handle.create_dataset(key, (n,) + dim, dtype=dtype)


def _write_group(h, i, p, item, cache, encoder, original):
    row, receipt = item
    option = receipt["alternative"]
    targets, prompts = option["targets"], option["prompts"]
    section = slice(i * 4, i * 4 + 4)
    h["targets"][section] = targets * 2
    h["prompts"][section] = prompts * 2
    with np.load(p / receipt["frame"], allow_pickle=False) as z:
        h["distractor_ids"][section] = z["distractor_ids"].astype(object)
        for key in ("gradient_target", "gradient_distractors", "gradient_distractor_mask"):
            h[key][section] = z[key]
        for key in ("actions", "state"):
            h[key][section] = np.repeat(z[key][None], 4, axis=0)
        for off in range(4):
            site, side = divmod(off, 2)
            prompt = prompts[side]
            mid = original.get((row["window_id"], targets[side], prompt))
            if not site and mid is not None:
                batch = cache.fetch([mid])
                if not all(np.array_equal(batch[k][0], z[k]) for k in ("actions", "state")):
                    raise ValueError("Layout control differs from the source window")
                context, mask = batch["context"][0], batch["context_mask"][0]
            else:
                context, mask = encoder.encode(dict(image=z["image"][site], wrist_image=z["wrist_image"][site],
                                                    state=z["state"], prompt=prompt))
                # Pi05Encoder adds hidden_dim to its metadata on the first call.
                if json.loads(json.dumps(encoder.metadata)) != cache.encoder_metadata:
                    raise ValueError("Frozen encoder, pooling, model code or checkpoint differs from base features")
            context = np.asarray(context, dtype=np.float16)
            mask = np.asarray(mask)
            if (context.shape != h["context"].shape[1:] or mask.shape != (len(context),)
                    or mask.dtype != np.bool_ or not mask.any() or not np.isfinite(context).all()):
                raise ValueError("Invalid layout prefix or attention mask")
            h["context"][4 * i + off] = context
            h["context_mask"][4 * i + off] = mask


def export(work_dir, preferences_dir, features, checkpoint_dir, output):
    from eval import build_layout_aug as aug
    from eval.pick_jacobian_replay import _digest
    root, output = Path(work_dir), Path(output)
    if output.exists():
        raise FileExistsError("Layout output already exists: " + str(output))
    plan = aug.load_plan(root)
    accepted = []
    for row, receipt in aug.cases(root, plan):
        if receipt is None:
            raise ValueError("Pending layout replay, finish this plan before exporting")
        if receipt["status"] == "complete":
            accepted.append((row, receipt))
    if not accepted:
        raise ValueError("No complete layout pairs. Inspect summary.json")
    cache = FeatureCache(features, preferences_dir)
    _compatibility(plan, cache)
    train = PairIndex(preferences_dir, "train")
    cache.require_index(train)
    by_prompt = _parents(train)
    ids = [row["window_id"] for row, _ in accepted]
    for row, _ in accepted:
        w = train.windows.get(row["window_id"])
        if not w or any(row[key] != w[key] for key in ("task_key", "window_start", "split_group_id", "split")):
            raise ValueError("Unknown layout training window")
    metadata = dict(schema=SCHEMA, split="train", mode=plan["mode"], layout_plan=_digest(plan),
                    receipts=_digest([rec for _, rec in accepted]), groups=len(ids),
                    preferences_fingerprint=cache.fingerprint, features_sha256=cache.sha256,
                    model_sha256=plan["model_sha256"], plan_id=plan["plan_id"])
    binding = json.dumps(metadata, sort_keys=True)
    encoder = Pi05Encoder(cache.encoder_metadata["config_name"], checkpoint_dir,
                          pool_grid=cache.encoder_metadata["pool_grid"])
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".partial")
    create = not partial.exists()
    with h5py.File(partial, "x" if create else "r+") as h:
        if create:
            _create(h, cache, ids, binding)
        if h.attrs["binding"] != binding or h["window_ids"].asstr()[:].tolist() != ids:
            raise ValueError("Partial layout export belongs to another experiment")
        start = int(h.attrs["completed"])
        if not 0 <= start <= len(ids):
            raise ValueError("Invalid partial export cursor")
        print("Exporting", len(ids), "paired layout groups, resuming at", start, flush=True)
        for i in range(start, len(ids)):
            _write_group(h, i, root, accepted[i], cache, encoder, by_prompt)
            h.flush()
            h.attrs.modify("completed", i + 1)
            h.flush()
            if i == start or (i + 1) % 25 == 0:
                print("Layout groups {}/{}".format(i + 1, len(ids)), flush=True)
        cache._check_unchanged()
        h.attrs["run_status"] = "complete"
    partial.rename(output)
    print("Wrote", output, "groups", len(ids), "alignment samples", 4 * len(ids))


class LayoutCache:
    """A supplemental train-only cache. Never contributes to preference or normalization."""

    def __init__(self, path, index, cache, labels):
        self.path = Path(path)
        self.include_distractors = labels.include_distractors
        self._stat = self._signature()
        label = labels.identity
        if (index.split != "train" or label["axes"] != "xy" or label["method"] != "full"
                or label["settings"]["phase"] != "approach" or label["settings"]["min_distance_mm"] != 0
                or label["settings"]["xyz_limit"] != 1.):
            raise ValueError("Layout supervision uses CF19 full XY approach labels with default bounds")
        with h5py.File(self.path, "r") as h:
            info = json.loads(h.attrs["binding"])
            _compatibility(info, cache)
            if (h.attrs["schema"] != SCHEMA or info["schema"] != SCHEMA or info["split"] != "train"
                    or h.attrs["run_status"] != "complete" or info["features_sha256"] != cache.sha256
                    or any(info[k] != label[k] for k in ("model_sha256", "plan_id"))):
                raise ValueError("Layout cache status, base features or Jacobian mismatch")
            ids = h["window_ids"].asstr()[:].tolist()
            if (not ids or len(ids) != len(set(ids)) or not set(ids).issubset(index.windows)
                    or info["groups"] != len(ids) or h.attrs["completed"] != len(ids)):
                raise ValueError("Layout parent missing from training split or repeated")
            n = len(ids) * 4
            if (h["context"].shape != (n, cache.context_length, cache.context_dim)
                    or h["context_mask"].shape != (n, cache.context_length)
                    or h["state"].shape != (n, 8) or h["actions"].shape != (n, 5, 7)):
                raise ValueError("Layout cache shapes differ from base features")
            for field in ("targets", "prompts"):
                values = h[field].asstr()[:].reshape(-1, 4)
                if (not np.array_equal(values[:, :2], values[:, 2:]) or np.any(values[:, 0] == values[:, 1])
                        or any(not s.strip() for s in values.flat)):
                    raise ValueError("Both prompts must be shared across distinct layouts")
            expected = {wid: i for i, wid in enumerate(labels.windows) if labels.splits[i] == "train"}
            actions = labels.actions[[expected[wid] for wid in ids]]
            if not np.array_equal(h["actions"][:], np.repeat(actions, 4, axis=0)):
                raise ValueError("Layout actions differ from recorded training windows")
            goals = h["gradient_target"][:]
            if goals.shape != (n, 5, 2) or not np.allclose(np.linalg.norm(goals, axis=(1, 2)), 1., atol=1e-5):
                raise ValueError("Invalid XY directions")
            validate_distractors(h["gradient_distractors"][:], h["gradient_distractor_mask"][:],
                                 h["distractor_ids"].asstr()[:].astype(str), goals, np.ones(n, bool),
                                 h["targets"].asstr()[:].astype(str))
        self.identity = dict(info, sha256=file_sha256(self.path))
        tasks = [index.windows[wid]["task_key"] for wid in ids]
        counts = Counter(tasks)
        self.probabilities = np.array([1. / counts[k] / len(counts) for k in tasks])

    def _signature(self):
        stat = self.path.stat()
        return stat.st_size, stat.st_mtime_ns

    def sample(self, steps, groups_per_step, seed):
        return np.random.default_rng(seed).choice(len(self.probabilities), size=(steps, groups_per_step),
                                                  p=self.probabilities)

    def fetch(self, groups):
        if self._signature() != self._stat:
            raise ValueError("Layout features changed during training")
        positions = (4 * np.asarray(groups)[:, None] + np.arange(4)).ravel()
        unique, inverse = np.unique(positions, return_inverse=True)
        keys = ["context", "context_mask", "actions", "state", "gradient_target"]
        if self.include_distractors:
            keys.extend(["gradient_distractors", "gradient_distractor_mask"])
        with h5py.File(self.path, "r") as h:
            batch = {k: h[k][unique][inverse].astype(bool if k.endswith("mask") else np.float32) for k in keys}
        if not batch["context_mask"].any(axis=1).all() or not all(np.isfinite(x).all() for x in batch.values()):
            raise ValueError("Invalid layout cache values")
        batch["context"] *= batch["context_mask"][..., None]
        batch["gradient_mask"] = np.ones(len(positions), np.float32)
        return batch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "preferences-dir", "features", "checkpoint-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    export(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
