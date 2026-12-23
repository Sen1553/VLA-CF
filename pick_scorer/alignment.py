"""Join offline directions to the exact prompt/action matches used by the scorer."""

from collections import defaultdict
import json

import h5py
import numpy as np

from .common import file_sha256


class GradientLabels:
    """A separate, immutable label file. No simulator evidence enters score()."""

    def __init__(self, path, cache):
        self.sha256 = file_sha256(path)
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["metadata_json"].item())
            ids, windows, splits, targets = (z[key] for key in (
                "match_ids", "window_ids", "splits", "scoring_object_ids"))
            self.actions, self.target, self.valid = (z[key] for key in ("actions", "directions", "valid"))
        if (meta.get("schema") != "pick_gradient_labels_v1" or
                meta.get("preferences_fingerprint") != cache.fingerprint or
                meta.get("horizon") != cache.horizon or cache.horizon != 5 or
                meta.get("axes") not in ("xy", "xyz") or meta.get("order") != "step_then_axis" or
                meta.get("units") != "raw_command" or meta.get("method") not in ("uniform", "weighted", "full")):
            raise ValueError("Incompatible gradient labels, preference indices or action coordinates")
        n = len(ids)
        if (not n or any(v.shape != (n,) or v.dtype.kind != "U" for v in (ids, windows, splits, targets))
                or len(set(ids)) != n or set(splits) != set(meta["splits"])
                or not set(splits) <= {"train", "validation", "test"}
                or self.actions.shape != (n, 5, 7) or self.target.shape != (n, 5, len(meta["axes"]))
                or self.valid.shape != (n,) or self.valid.dtype != np.bool_
                or self.target.dtype != np.float32 or self.actions.dtype != np.float32
                or not np.isfinite(self.actions).all() or not np.isfinite(self.target).all()):
            raise ValueError("Invalid gradient label arrays")
        if (not np.allclose(np.linalg.norm(self.target[self.valid], axis=(1, 2)), 1., atol=1e-5)
                or np.any(self.target[~self.valid])):
            raise ValueError("Gradient directions must be unit vectors or masked zeros")
        self.row = {mid: i for i, mid in enumerate(ids.tolist())}
        self.windows, self.splits, self.targets = windows, splits, targets
        self.identity = {key: meta[key] for key in ("schema", "axes", "method", "plan_id", "model_sha256", "settings")}
        self.identity["labels_sha256"] = self.sha256

    def require_index(self, index, cache):
        """Verify the entire requested split, including matches not drawn this epoch."""
        cache.require_index(index)
        ids = [mid for mid in cache.match_ids if mid in index.matches]
        if {mid for mid, i in self.row.items() if self.splits[i] == index.split} != set(index.matches):
            raise ValueError("Gradient labels do not cover exactly the requested " + index.split + " matches")
        positions = [self.row[mid] for mid in ids]
        if any(self.windows[i] != index.matches[mid]["window_id"] or
               self.targets[i] != index.matches[mid]["scoring_object_id"] for i, mid in zip(positions, ids)):
            raise ValueError("Gradient match/window/target provenance differs from preference indices")
        with h5py.File(cache.path, "r") as h:
            cached = h["actions"][[i for i, mid in enumerate(cache.match_ids) if mid in index.matches]]
        if not np.array_equal(self.actions[positions], cached):
            raise ValueError("Gradient labels and cached raw actions disagree in " + index.split)
        count = int(self.valid[positions].sum())
        if not count:
            raise ValueError("No valid gradient labels in " + index.split + ". Check label coverage and filters.")
        return {"valid": count, "total": len(ids)}

    def attach(self, batch, ids):
        positions = [self.row[mid] for mid in ids]
        batch["gradient_target"] = self.target[positions]
        batch["gradient_mask"] = self.valid[positions].astype(np.float32)

    def attach_pairs(self, batch, rows):
        # pair_batch concatenates all positives followed by all negatives.
        self.attach(batch, [row[side + "_match_id"] for side in ("positive", "negative") for row in rows])


def _statistics(rows):
    if not rows:
        return {"count": 0, "mean_cosine": None}
    cos, norm = np.asarray(rows, dtype=float).T
    return dict(count=len(rows), mean_cosine=float(cos.mean()), positive_fraction=float((cos > 0).mean()),
                mean_norm=float(norm.mean()), zero_count=int((norm == 0).sum()))


def _swap_groups(index, measures, paired):
    """For complete swaps only, group by target and recover the collection instruction."""
    actual, alternate = defaultdict(dict), defaultdict(dict)
    branches = {k: [] for k in ("matched", "alternate", "neither")}
    for pair, margin in paired:
        pos, neg = (index.matches[pair[s + "_match_id"]] for s in ("positive", "negative"))
        window = index.windows[pos["window_id"]]
        picked = window.get("trajectory_picked_object_id")
        if picked and picked != pos["scoring_object_id"]:
            raise ValueError("Recorded pick disagrees with the window target for " + pair["pair_id"])
        for group, match in ((actual, pos), (alternate, neg)):
            mid = match["match_id"]
            group[match["scoring_object_id"]][mid] = measures[mid]

        # Match the exact recorded instruction, as in replay_pick_guidance.
        # Without an observed pick we cannot classify the original rollout.
        prompt = window.get("collection_prompt") if picked else None
        side = ("matched" if prompt == pos["scoring_prompt"] else
                "alternate" if prompt == neg["scoring_prompt"] else "neither")
        branches[side].append((pair, margin))

    by_branch = {}
    for side, rows in branches.items():
        report = dict(pairs=len(rows), pair_ids=sorted(p["pair_id"] for p, _ in rows),
                      windows=len({p["positive_window_id"] for p, _ in rows}),
                      initial_states=len({p["positive_split_group_id"] for p, _ in rows}))
        if side != "neither":
            key, column = ("positive_match_id", 0) if side == "matched" else ("negative_match_id", 1)
            # On a wrong pick, use the negative match's own instruction and
            # its positive (toward-goal) reference direction, never its inverse.
            report.update(_statistics([measures[p[key]] for p, _ in rows]))
            report["prefer_own_fraction"] = (float(np.mean([m[column] > 0 for _, m in rows]))
                                             if rows else None)
        by_branch[side] = report
    return dict(by_actual_target={k: _statistics(list(v.values())) for k, v in actual.items()},
                by_alternate_target={k: _statistics(list(v.values())) for k, v in alternate.items()},
                by_collection_branch=by_branch)


def evaluate_alignment(params, index, cache, labels, batch_size, predict, *, group_swaps=False):
    """Score each eligible match once, irrespective of how often it is paired."""
    ids = sorted(mid for mid in index.matches if labels.valid[labels.row[mid]])
    if not ids or batch_size < 1:
        raise ValueError("Alignment evaluation requires a positive batch size and valid labels")
    measures, unit, by_task = {}, {}, defaultdict(list)
    sides = {"matched": [], "alternate": []}
    for start in range(0, len(ids), batch_size):
        group = ids[start:start + batch_size]
        padded = group + [group[-1]] * (batch_size - len(group))
        batch = cache.fetch(padded)
        labels.attach(batch, padded)
        cosines, norms, gradients = map(np.asarray, predict(params, batch))
        if not all(np.isfinite(x).all() for x in (cosines, norms, gradients)):
            raise FloatingPointError("Nonfinite validation action gradient")
        for i, mid in enumerate(group):
            match = index.matches[mid]
            window = index.windows[match["window_id"]]
            measures[mid] = (float(cosines[i]), float(norms[i]))
            unit[mid] = gradients[i]
            sides["matched" if match["match_label"] else "alternate"].append(measures[mid])
            by_task[window.get("task_key", window["scene_id"])].append(measures[mid])

    # With the observation and actions fixed, each prompt should make its
    # gradient favor its own direction over the other prompt's direction.
    margins, paired = [], []
    for pair in index.pair_rows:
        p, n = pair["positive_match_id"], pair["negative_match_id"]
        if pair["pair_type"] != "instruction_swap" or p not in unit or n not in unit:
            continue
        difference = labels.target[labels.row[p]] - labels.target[labels.row[n]]
        margins.append((np.vdot(unit[p], difference), -np.vdot(unit[n], difference)))
        if group_swaps:
            paired.append((pair, margins[-1]))
    swap = {"pairs": len(margins), "both_prefer_own_fraction": None, "mean_margin": None}
    if margins:
        margins = np.asarray(margins, dtype=float)
        swap.update(both_prefer_own_fraction=float(np.mean((margins > 0).all(axis=1))),
                    mean_margin=float(margins.mean()))
    return dict(labels=labels.identity, total_matches=len(index.matches),
                overall=_statistics(list(measures.values())),
                by_role={key: _statistics(rows) for key, rows in sides.items()},
                by_task={key: _statistics(rows) for key, rows in by_task.items()}, instruction_swap=swap,
                **(_swap_groups(index, measures, paired) if group_swaps else {}))


def format_alignment(report):
    def fmt(value):
        return "n/a" if value is None else "{:+.4f}".format(value)

    overall, roles, swap = report["overall"], report["by_role"], report["instruction_swap"]
    both = swap["both_prefer_own_fraction"]
    line = ("Gradient | valid={}/{} cos={} matched={} alternate={} swap_both={} (n={})".format(
        overall["count"], report["total_matches"], fmt(overall["mean_cosine"]),
        fmt(roles["matched"]["mean_cosine"]), fmt(roles["alternate"]["mean_cosine"]),
        "{:.1%}".format(both) if both is not None else "n/a", swap["pairs"]))
    if "by_collection_branch" not in report:
        return line
    lines = [line, "Complete swaps only | cosine for each instruction"]
    for group in ("by_actual_target", "by_alternate_target"):
        lines.append("{} | ".format(group) + "  ".join(
            "{}={} (n={})".format(k, fmt(v["mean_cosine"]), v["count"]) for k, v in sorted(report[group].items())))
    branches = report["by_collection_branch"]
    for key in ("matched", "alternate"):
        v = branches[key]
        lines.append("Collection {} | pairs={} states={} cos={} positive={} prefer_own={}".format(
            key, v["pairs"], v["initial_states"], fmt(v["mean_cosine"]),
            "{:.1%}".format(v["positive_fraction"]) if v["pairs"] else "n/a",
            "{:.1%}".format(v["prefer_own_fraction"]) if v["pairs"] else "n/a"))
    lines.append("Collection neither/unverified | pairs={}".format(branches["neither"]["pairs"]))
    return "\n".join(lines)
