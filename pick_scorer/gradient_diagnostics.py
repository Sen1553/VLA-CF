"""Check independent, single-instruction gradients on recorded pick windows.

The two sides of an offline instruction swap share observations and actions.
Each side uses only its own score. Matched refers to the observed behavior,
which may differ from the instruction originally issued during collection.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .cache import FeatureCache, pair_batch
from .common import file_sha256, preference_fingerprint
from .data import PairIndex
from .inference import PickScorer


_EPS = 1e-8


def _xyz_metrics(matched, alternate):
    """Norms and cosine in the 5 x 3 raw translation coordinates."""
    a, b = (float(np.linalg.norm(g)) for g in (matched, alternate))
    cosine = None
    if min(a, b) > _EPS:
        cosine = float(np.clip(np.vdot(matched, alternate) / (a * b), -1.0, 1.0))
    return {"matched_norm": a, "alternate_norm": b, "raw_cosine": cosine}


def _perturbations(actions, matched, alternate, step_norm, xyz_limit, rng):
    """Perturb XYZ only. Preserve the original command, rotation and gripper."""
    original = np.asarray(actions, dtype=np.float64)
    xyz = original[:, :3]
    if np.any(np.abs(xyz) > xyz_limit):
        raise ValueError("Recorded XYZ exceeds --xyz-limit. Check controller units and limits.")

    result = {"original": original.tolist()}
    # Use the same random direction for both controls, matching the actual
    # norm of each direct step after clipping to the controller bounds.
    direction = rng.standard_normal(xyz.shape)
    direction /= np.linalg.norm(direction)
    for key, gradient in (("matched", matched), ("alternate", alternate)):
        norm = np.linalg.norm(gradient)
        command = original.copy()
        if norm > _EPS:
            command[:, :3] = np.clip(xyz + gradient * (step_norm / norm), -xyz_limit, xyz_limit)
        result[key] = command.tolist()
        random = direction * np.linalg.norm(command[:, :3] - xyz)
        # Reflect components hitting a bound without changing the L2 norm.
        control = original.copy()
        control[:, :3] += np.where(np.abs(xyz + random) > xyz_limit, -random, random)
        result[key + "_random"] = control.tolist()
    return result


def _summary(rows):
    def values(key):
        return [row["xyz"][key] for row in rows if row["xyz"][key] is not None]

    result = {"pairs": len(rows), "windows": len({r["window_id"] for r in rows}),
              "initial_states": len({r["split_group_id"] for r in rows}),
              "cosine_valid_pairs": len(values("raw_cosine"))}
    for key in ("matched_norm", "alternate_norm", "raw_cosine"):
        items = values(key)
        result["mean_" + key] = float(np.mean(items)) if items else None
        if key.endswith("_norm"):
            result[key.removesuffix("_norm") + "_nonzero_rate"] = sum(value > _EPS for value in items) / len(rows)
    return result


def _by(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    return {name: _summary(group) for name, group in sorted(groups.items())}


def diagnose(preferences_dir, features, checkpoint, split="validation", batch_size=16, *,
             step_norm=0.05, xyz_limit=1.0, seed=7, include_replay=False, object_pair=None):
    """Diagnose every selected swap. Exclude invalid baselines only from replay."""
    if split not in ("validation", "test"):
        raise ValueError("Use a held-out validation or test split")
    if batch_size < 1 or seed < 0:
        raise ValueError("batch_size must be positive and seed nonnegative")
    if not np.isfinite([step_norm, xyz_limit]).all() or not 0 < step_norm <= xyz_limit <= 1:
        raise ValueError("Require finite 0 < step_norm <= xyz_limit <= 1 in LIBERO controller units")
    if object_pair is not None and (len(object_pair) != 2 or len(set(object_pair)) != 2):
        raise ValueError("Expected two distinct object IDs for --object-pair")

    index = PairIndex(preferences_dir, split)
    swaps = [i for i, row in enumerate(index.pair_rows) if row["pair_type"] == "instruction_swap"]
    if object_pair is not None:
        wanted = set(object_pair)
        swaps = [i for i in swaps if {
            index.matches[index.pair_rows[i][side + "_match_id"]]["scoring_object_id"]
            for side in ("positive", "negative")} == wanted]
    if not swaps:
        raise ValueError("No instruction_swap pairs in {} for the requested selection".format(split))
    cache = FeatureCache(features, preferences_dir)
    cache.require_index(index)
    checkpoint_hash = file_sha256(checkpoint)
    scorer = PickScorer(checkpoint)
    meta, config = scorer.metadata, scorer.config
    if meta["preferences_fingerprint"] != cache.fingerprint or meta["encoder"] != cache.encoder_metadata:
        raise ValueError("Checkpoint data/encoder provenance differs from cache")
    if (config.context_dim, config.context_length, config.horizon) != (
            cache.context_dim, cache.context_length, cache.horizon):
        raise ValueError("Checkpoint and feature dimensions disagree")
    if include_replay and config.horizon != 5:
        raise ValueError("LIBERO gradient replay uses 5-step executed windows")
    provenance = {"split": split, "checkpoint_sha256": checkpoint_hash,
                  "preferences_fingerprint": cache.fingerprint, "feature_cache_sha256": cache.sha256,
                  "step_norm": step_norm, "xyz_limit": xyz_limit, "seed": seed}
    records = []
    skipped = []
    peak_xyz = 0.0
    for start in range(0, len(swaps), batch_size):
        positions = swaps[start:start + batch_size]
        count = len(positions)
        positions += [positions[-1]] * (batch_size - count)
        batch, pairs = pair_batch(index, cache, positions)
        for name in ("state", "actions"):
            if not np.array_equal(batch[name][:batch_size], batch[name][batch_size:]):
                raise ValueError("Cached instruction_swap sides differ in " + name)
        # The scorer has independent samples along the batch axis. Swapping
        # one prompt does not enter the other prompt's gradient computation.
        gradients = scorer.action_gradient(batch["context"], batch["context_mask"], batch["state"], batch["actions"])
        gradients = np.asarray(gradients, dtype=np.float64)
        if not np.isfinite(gradients).all():
            raise FloatingPointError("Nonfinite action gradient")
        matched, alternate = np.split(gradients[..., :3], 2)
        for i, pair in enumerate(pairs[:count]):
            pos = index.matches[pair["positive_match_id"]]
            neg = index.matches[pair["negative_match_id"]]
            if pos["scoring_prompt"] == neg["scoring_prompt"]:
                raise ValueError("instruction_swap requires two distinct prompts")
            window = index.windows[pair["positive_window_id"]]
            row = {**provenance, "pair_id": pair["pair_id"],
                   "source_sha256": index.source_manifest[window["source_id"]]["sha256"],
                   "target_object_id": pos["scoring_object_id"], "distractor_object_id": neg["scoring_object_id"],
                   "target_prompt": pos["scoring_prompt"], "distractor_prompt": neg["scoring_prompt"],
                   "xyz": _xyz_metrics(matched[i], alternate[i])}
            for name in ("source_id", "trajectory_id", "window_id", "window_start", "phase", "split_group_id"):
                row[name] = window[name]
            records.append(row)
            if include_replay:
                # The original rollout is ground truth. Clipping it would change the
                # baseline, the replay fidelity check and the perturbation budget.
                xyz = batch["actions"][i, :, :3]
                magnitude = np.abs(xyz)
                peak = float(magnitude.max())
                peak_xyz = max(peak_xyz, peak)
                if peak > xyz_limit:
                    t, axis = np.unravel_index(magnitude.argmax(), magnitude.shape)
                    skipped.append(dict(row, reason="recorded_xyz_out_of_bounds",
                                        step=int(t), axis="xyz"[axis], value=float(xyz[t, axis]),
                                        max_abs_xyz=peak))
                    continue
                # Keep repeated matched windows identical across alternative prompts.
                row["schema"] = "pick_gradient_replay_v2"
                identifier = hashlib.sha256(window["window_id"].encode("utf-8")).digest()
                rng = np.random.default_rng([seed, int.from_bytes(identifier[:8], "little")])
                row["actions"] = _perturbations(batch["actions"][i], matched[i], alternate[i],
                                                step_norm, xyz_limit, rng)

    if file_sha256(checkpoint) != checkpoint_hash or preference_fingerprint(preferences_dir) != cache.fingerprint:
        raise ValueError("Checkpoint or preference indices changed during diagnostics")
    report = {**provenance, "schema": "pick_gradient_diagnostics_v2", "checkpoint_epoch": meta["epoch"],
              "state_mode": config.state_mode, "action_mode": config.action_mode, "nonzero_threshold": _EPS,
              "overall": _summary(records), "by_phase": _by(records, "phase"),
              "by_target": _by(records, "target_object_id"), "warnings": [],
              "interpretation": "Raw XYZ gradients under swapped instructions. Sensitivity alone does not establish "
                                "movement toward a target or successful grasping."}
    if object_pair is not None:
        report["object_pair"] = sorted(object_pair)
    if include_replay:
        eligible = [r for r in records if "actions" in r]
        report["replay"] = {"requested_pairs": len(records), "exported_pairs": len(eligible),
                            "skipped_pairs": len(skipped), "max_abs_xyz": peak_xyz,
                            "skipped_windows": len({r["window_id"] for r in skipped}),
                            "eligible_by_target": _by(eligible, "target_object_id"), "skipped": skipped}
        if skipped:
            report["warnings"].append(
                "Recorded XYZ outside +/-{} in {} swaps. Counted in gradient statistics, "
                "excluded from replay. See replay.skipped.".format(xyz_limit, len(skipped)))
        records = eligible
    if "target_selection" not in report["by_phase"]:
        report["warnings"].append("No target_selection swaps. Early guidance was not assessed.")
    if len(report["by_target"]) < 2:
        report["warnings"].append("Only one matched target appears. The opposite behavior was not evaluated.")
    return report, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preferences-dir", "features", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--object-pair", nargs=2, metavar=("ID1", "ID2"),
                        help="Only these two object IDs, in either instruction order")
    parser.add_argument("--replay-output", type=Path, help="Optional JSONL of bounded action variants for replay")
    parser.add_argument("--step-norm", type=float, default=0.05, help="L2 step budget across the full XYZ window")
    parser.add_argument("--xyz-limit", type=float, default=1.0, help="Absolute per-component XYZ command bound")
    parser.add_argument("--seed", type=int, default=7)
    args = vars(parser.parse_args(argv))
    output, replay = args.pop("output"), args.pop("replay_output")
    if output.exists() or (replay and (replay.exists() or replay.resolve() == output.resolve())):
        raise FileExistsError("Choose distinct, unused diagnostic and replay paths")
    report, records = diagnose(**args, include_replay=replay is not None)
    if replay and records:
        replay.parent.mkdir(parents=True, exist_ok=True)
        with replay.open("x", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print("Replay inputs:", replay)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if replay:
        print("Replay: {exported_pairs}/{requested_pairs} swaps exported, {skipped_windows} windows "
              "excluded, max |XYZ|={max_abs_xyz:.8g}".format(**report["replay"]))
    for name, group in [("overall", report["overall"]), *report["by_phase"].items()]:
        cosine = group["mean_raw_cosine"]
        print("{} | swaps={} | nonzero XYZ matched={:.1%} alternate={:.1%} | mean cosine={} (n={})".format(
            name, group["pairs"], group["matched_nonzero_rate"], group["alternate_nonzero_rate"],
            "N/A" if cosine is None else f"{cosine:.4f}", group["cosine_valid_pairs"]))
    print(report["interpretation"])
    for warning in report["warnings"]:
        print("WARNING:", warning)
    print("Report:", output)
    if replay and not records:
        raise SystemExit("No replayable windows. Gradient report saved. Check controller units and limits.")


if __name__ == "__main__":
    main()
