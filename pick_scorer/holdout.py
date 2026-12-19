"""Merge preference indices before feature export, optionally reserving entire tasks."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import tempfile

from eval.pick_preference_dataset import PreferenceDataset, SCHEMA

from .common import preference_fingerprint, read_jsonl, write_json
from .data import ONE_SIDED_SWAP_CAP, PairIndex, priority_policy, validate_priority


_SPLITS = ("train", "validation", "test")
_NAMES = ("episodes", "windows", "matches", "pairs")


def _relative(path, root):
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:  # Different drives on Windows.
        return path.as_posix()


def _resolve(selectors, tasks):
    """Resolve full task keys or suite-qualified, one-based BDDL numbers."""
    result = set()
    for selector in selectors:
        short = re.fullmatch(r"(\w+):(\d+)", selector.lower())
        candidates = []
        for task in tasks:
            m = re.fullmatch(r"libero_cf_(\w+)/(\d+)-[^/]+\.bddl", task)
            if task == selector or (short and m and m[1] == short[1] and int(m[2]) == int(short[2])):
                candidates.append(task)
        if len(candidates) != 1:
            raise ValueError("Unknown or ambiguous held-out task {!r}. Tasks with pairs: {}".format(
                selector, ", ".join(sorted(tasks))))
        result.add(candidates[0])
    return result


def _episode(row):
    return row["source_id"], row["trajectory_id"]


def _read(directory):
    dataset = PreferenceDataset(directory)
    episodes = {}
    for e in read_jsonl(directory / "episodes.jsonl"):
        if _episode(e) in episodes or e.get("split") not in _SPLITS:
            raise ValueError("Invalid or duplicate episode " + str(_episode(e)))
        episodes[_episode(e)] = e
    windows = {}
    for w in dataset.iter_review_windows():
        if w.pop("paired"):
            windows[w["window_id"]] = w
    # Old VLM exports store task identity only in the audit file. Never infer
    # it from the original scene name, which can be shared by multiple suites.
    audit = directory / "vlm_votes.jsonl"
    if any(not w.get("task_key") for w in windows.values()) and audit.exists():
        for vote in read_jsonl(audit):
            w = windows.get(vote["window_id"])
            if w is not None and w.setdefault("task_key", vote["task"]) != vote["task"]:
                raise ValueError("Inconsistent task votes for " + w["window_id"])
    for wid, w in windows.items():
        e = episodes.get(_episode(w))
        if e is None:
            raise ValueError("{} has no source episode".format(wid))
        task = w.get("task_key") or e.get("task_key")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("{} lacks task_key. Use VLM preferences with task metadata.".format(wid))
        w["task_key"] = task
        if (e.setdefault("task_key", task) != task
                or any(e[k] != w[k] for k in ("scene_id", "split_group_id", "split"))):
            raise ValueError("{} disagrees with its episode".format(wid))
    return dataset.manifest, episodes, windows


def _limit_train_swaps(pairs, windows, matches, by_task):
    """Thin negative-only instructions after splitting. Keep all action comparisons."""
    swaps = [p for p in pairs if p["split"] == "train" and p["pair_type"] == "instruction_swap"]

    def target(p, side):
        w = windows[p["positive_window_id"]]
        return (p["task_key"], w.get("scene_variant_id") or w["scene_id"],
                matches[p[side + "_match_id"]]["scoring_object_id"])

    def order(p):
        w = windows[p["positive_window_id"]]
        rival = target(p, "negative")[-1]
        voted = w.get("opponent_sources", {}).get(rival) == "vlm"
        tier = p.get("sampling", {}).get("tier", "standard")
        return (tier == "weak", not voted, tier == "standard", p["pair_id"])

    # Removing the only outgoing example of Y can make X > Y one-sided.
    # Recheck in the retained set, never borrowing support from held-out rows.
    initial = len(swaps)
    cross_positives = {target(p, "positive") for p in pairs
                       if p["split"] == "train" and p["pair_type"] == "cross_trajectory"}
    dropped = set()
    while swaps:
        positives = cross_positives | {target(p, "positive") for p in swaps}
        extra = [p for p in swaps if target(p, "negative") not in positives]
        quota = int((len(swaps) - len(extra)) * ONE_SIDED_SWAP_CAP / (1 - ONE_SIDED_SWAP_CAP))
        if len(extra) <= quota:
            break
        # One auxiliary instruction per window, taking turns across tasks.
        pools = defaultdict(list)
        seen = set()
        for p in sorted(extra, key=order):
            if p["positive_window_id"] not in seen:
                pools[p["task_key"]].append(p)
                seen.add(p["positive_window_id"])
        ranked = sorted((n, order(p), p["pair_id"]) for pool in pools.values() for n, p in enumerate(pool))
        selected = {pid for _, _, pid in ranked[:quota]}
        dropped.update(p["pair_id"] for p in extra if p["pair_id"] not in selected)
        swaps = [p for p in swaps if p["pair_id"] not in dropped]

    if initial and not swaps and not cross_positives:
        raise ValueError("No supported train swaps. Combine more tasks or omit --limit-one-sided-swaps.")
    for p in swaps:
        p["one_sided_swap"] = target(p, "negative") not in positives
    for p in pairs:
        if p["pair_id"] in dropped:
            by_task[p["task_key"]]["train"] -= 1
            by_task[p["task_key"]]["excluded_one_sided"] += 1
    return [p for p in pairs if p["pair_id"] not in dropped], {
        "train_swaps_before": initial, "train_swaps_after": len(swaps),
        "one_sided_kept": sum(p["one_sided_swap"] for p in swaps), "removed": len(dropped),
    }


def combine(preferences_dirs, output_dir, holdout=(), *, limit_one_sided_swaps=False):
    """Preserve upstream splits except for promotion of held-out tasks to test.

    A shared reset in multiple splits is reserved for the most protected split.
    No preference is synthesized, and no HDF5 or model is opened here.
    """
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory: " + str(output))
    inputs, sources, episodes, windows, matches, pairs = [], {}, {}, {}, {}, []
    policy = None
    for path in preferences_dirs:
        directory = Path(path).resolve()
        manifest, local_episodes, local_windows = _read(directory)
        if manifest.get("one_sided_swap_cap") is not None:
            raise ValueError("Merge the original preference indices before limiting one-sided swaps.")
        incoming = priority_policy(manifest)
        if inputs and incoming != policy:
            raise ValueError("Cannot merge different pair_sampling policies. Rebuild all inputs with the same policy.")
        policy = incoming
        inputs.append({"path": _relative(directory, output), "fingerprint": preference_fingerprint(directory),
                       "label_version": manifest.get("label_version")})
        for s in manifest["sources"]:
            source = dict(s, path=_relative((directory / s["path"]).resolve(), output))
            previous = sources.setdefault(s["source_id"], source)
            if (previous["sha256"], previous["size_bytes"]) != (s["sha256"], s["size_bytes"]):
                raise ValueError("Conflicting source metadata for " + s["source_id"])
        if windows.keys() & local_windows.keys():
            raise ValueError("Overlapping paired windows. Supply each annotated window once.")
        windows.update(local_windows)
        for key, row in local_episodes.items():
            prior = episodes.setdefault(key, row)
            if any(row[k] != prior[k] for k in ("split", "split_group_id", "scene_id")):
                raise ValueError("Inconsistent episode metadata for " + str(key))
            if row.get("task_key") and prior.setdefault("task_key", row["task_key"]) != row["task_key"]:
                raise ValueError("Inconsistent task for " + str(key))
        for m in read_jsonl(directory / "matches.jsonl"):
            if m["window_id"] in local_windows:
                if m["match_id"] in matches:
                    raise ValueError("Duplicate match_id " + m["match_id"])
                matches[m["match_id"]] = m
        pairs.extend(read_jsonl(directory / "pairs.jsonl"))

    tasks = {w["task_key"] for w in windows.values()}
    held = _resolve(holdout, tasks)
    reserved = defaultdict(int)
    for e in episodes.values():
        split = "test" if e.get("task_key") in held else e["split"]
        group = e["split_group_id"]
        reserved[group] = max(reserved[group], _SPLITS.index(split))

    by_task = {task: Counter(dict.fromkeys(_SPLITS, 0)) for task in sorted(tasks)}
    kept = []
    for pair in pairs:
        if policy:
            validate_priority(pair)
        sides = [windows[pair[side + "_window_id"]] for side in ("positive", "negative")]
        task = sides[0]["task_key"]
        if sides[1]["task_key"] != task:
            raise ValueError("Pair crosses task boundaries: " + pair["pair_id"])
        if pair["pair_type"] not in ("instruction_swap", "cross_trajectory"):
            raise ValueError("Only instruction_swap and cross_trajectory are supported")
        count = by_task[task]
        if held and task not in held and pair["split"] == "test":
            count["excluded_other_test"] += 1
            continue
        split = "test" if task in held else pair["split"]
        if any(reserved[w["split_group_id"]] > _SPLITS.index(split) for w in sides):
            count["excluded_shared_reset"] += 1
            continue
        count[split] += 1
        kept.append(dict(pair, task_key=task, original_split=pair["split"], split=split))
    if not kept:
        raise ValueError("No preference pairs to merge")
    if limit_one_sided_swaps:
        kept, swap_report = _limit_train_swaps(kept, windows, matches, by_task)
    used = {p[side + "_match_id"] for p in kept for side in ("positive", "negative")}

    def tagged(row, task):
        return dict(row, task_key=task, original_split=row["split"],
                    split="test" if task in held else row["split"])

    rows = {"pairs": kept}
    rows["matches"] = [tagged(m, windows[m["window_id"]]["task_key"]) for k, m in matches.items() if k in used]
    used_windows = {m["window_id"] for m in rows["matches"]}
    rows["windows"] = [tagged(w, w["task_key"]) for k, w in windows.items() if k in used_windows]
    counts = Counter(map(_episode, rows["windows"]))
    rows["episodes"] = [dict(tagged(e, e["task_key"]), paired_windows=counts[key])
                        for key, e in episodes.items() if key in counts]
    source_ids = {w["source_id"] for w in rows["windows"]}
    manifest = {
        "schema": SCHEMA, "run_status": "complete", "sampling_policy": "task_target_v1",
        "sources": [s for sid, s in sources.items() if sid in source_ids],
        "files": {name: name + ".jsonl" for name in _NAMES}, "report": "report.json",
        "pair_types": sorted({p["pair_type"] for p in kept}),
        "held_out_tasks": sorted(held), "inputs": inputs,
    }
    report = {"held_out_tasks": sorted(held), "pairs_by_task": by_task, "split_counts": {}}
    if limit_one_sided_swaps:
        manifest["one_sided_swap_cap"] = ONE_SIDED_SWAP_CAP
        report["swap_limit"] = swap_report
    if policy:
        manifest["pair_sampling"] = report["pair_sampling"] = policy
    for split in _SPLITS:
        stats = {name: sum(r["split"] == split for r in data) for name, data in rows.items()}
        stats["initial_groups"] = len({e["split_group_id"] for e in rows["episodes"] if e["split"] == split})
        kinds = Counter(p["pair_type"] for p in kept if p["split"] == split)
        stats.update(instruction_swap=kinds["instruction_swap"], cross_trajectory=kinds["cross_trajectory"])
        stats["cross_by_task"] = Counter(p["task_key"] for p in kept
                                         if p["split"] == split and p["pair_type"] == "cross_trajectory")
        report["split_counts"][split] = stats

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "index"
        stage.mkdir()
        for name, data in rows.items():
            with (stage / (name + ".jsonl")).open("x", encoding="utf-8") as stream:
                for row in data:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(stage / "manifest.json", manifest)
        if policy or limit_one_sided_swaps:
            index = PairIndex(stage, "train")
            if policy:
                report["priority_sampling"] = index.priority_sampling
            if limit_one_sided_swaps:
                report["swap_limit"]["expected_fraction"] = index.one_sided_swap_fraction
        write_json(stage / "report.json", report)
        PreferenceDataset(stage)
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences-dirs", required=True, nargs="+", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit-one-sided-swaps", action="store_true",
                        help="Cap negative-only targets at 25%% of train swaps, by count and expected draws.")
    parser.add_argument("--holdout", nargs="+", default=(),
                        help="Full task keys or suite:one-based-number, e.g. spatial:10 ood:05")
    args = parser.parse_args(argv)
    report = combine(args.preferences_dirs, args.output_dir, args.holdout,
                     limit_one_sided_swaps=args.limit_one_sided_swaps)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if any(not report["split_counts"][split]["pairs"] for split in ("train", "validation")):
        print("Audit only. Training requires both train and validation pairs.")


if __name__ == "__main__":
    main()
