"""Compare two scorers on paired XY / 0.05 / five-step replay reports.

Both reports need their original JSONL plans. With an existing ablation
manifest the phase slices use the same window IDs as the earlier experiment.
The two instructions in a comparison must include the collection prompt.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from eval import ablate_pick_guidance as ablate
from eval.replay_pick_guidance import IDENTITY, _collection_branch
from pick_scorer.common import file_sha256, read_json, read_jsonl
from pick_scorer.guidance_actions import perturbations, window_rng


def _load(path, plan):
    plan = plan or path.with_suffix(".jsonl")
    report, rows = read_json(path), read_jsonl(plan)
    expected = {r["pair_id"]: r for r in rows}
    if len(expected) != len(rows) or len({r["window_id"] for r in rows}) != len(rows):
        raise ValueError("Expected one unique comparison per window in " + str(plan))
    settings = {k: report[k] for k in ablate.PROVENANCE}
    if report["split"] not in ("validation", "test") or not np.isfinite(report["atol"]) or report["atol"] < 0:
        raise ValueError("Expected held-out replays with a finite nonnegative tolerance")
    cases = ablate._validate_report(report, "xy05", file_sha256(plan), expected, settings)
    for pid, row in expected.items():
        case = cases[pid]
        if _collection_branch(row, case["collection_prompt"]) != case["collection_branch"]:
            raise ValueError("Inconsistent collection instruction for " + pid)
        # The paired random direction comes from the window seed. Clipping
        # may shorten a perturbation, so test each control at its actual L2.
        actions = row["actions"]
        original = np.asarray(actions["original"])
        for name in ("matched", "alternate"):
            delta = np.asarray(actions[name]) - original
            norm = float(np.linalg.norm(delta))
            if norm > 1e-8:
                control = perturbations(original, delta[:, :3], delta[:, :3], min(norm, row["step_norm"]), row["xyz_limit"],
                                        window_rng(row["seed"], row["window_id"]), guidance_axes="xy")
                if not np.allclose(actions[name + "_random"], control["matched_random"], rtol=0, atol=1e-8):
                    raise ValueError("Random control changed for " + pid)
    return report, cases, expected


def _phase_map(path, baseline):
    if path is None:
        return {}
    manifest = read_json(path)
    phases = manifest["phases"]
    if (manifest["schema"] != ablate.SCHEMA
            or manifest["plans"]["xy05"]["sha256"] != baseline["replay_input_sha256"]
            or set(phases) != {r["pair_id"] for r in baseline["cases"]}
            or not set(phases.values()).issubset(ablate.PHASES)):
        raise ValueError("Phase manifest does not match the baseline XY plan")
    return phases


def _check_pair(pid, old, new, old_plan, new_plan):
    keys = (*IDENTITY, "collection_prompt", "collection_branch", "target_prompt", "distractor_prompt")
    if (any(old[k] != new[k] for k in keys)
            or old_plan["source_sha256"] != new_plan["source_sha256"]
            or old_plan["actions"]["original"] != new_plan["actions"]["original"]):
        raise ValueError("Unpaired replay inputs for " + pid)
    if old["status"] != "complete" or new["status"] != "complete":
        return False
    for name in ("original", "matched_random", "alternate_random"):
        if not np.allclose(old_plan["actions"][name], new_plan["actions"][name], rtol=0, atol=1e-10):
            continue  # Random controls can legitimately differ after clipping.
        a, b = old["branches"][name], new["branches"][name]
        if (not np.allclose(a["endpoint_m"], b["endpoint_m"], rtol=0, atol=1e-5)
                or any(abs(a[k] - b[k]) > .05 for k in ("relative_mm", "relative_xy_mm", "target_mm", "distractor_mm"))):
            raise ValueError(name.capitalize() + " replay changed for " + pid)
    return True


def _summary(scope, ids, cases, old, new):
    # Under each collection prompt the two models see the same original action.
    # A phase slice contains only active windows, with no zero-filled rows.
    states = defaultdict(list)
    for i in ids:
        states[cases[i]["split_group_id"]].append(i)
    result = {name: ablate._group_stats(scope, ids, cases, values, set(ids))
              for name, values in (("baseline", old), ("aligned", new))}
    for name, values in (("baseline", old), ("aligned", new)):
        means = [sum(values[i]["xy_gain_mm"] for i in group) / len(group) for group in states.values()]
        result[name]["state_mean_xy_mm"] = sum(means) / len(means)
    delta = {key: result["aligned"][key] - result["baseline"][key]
             for key in result["baseline"] if key.endswith("_mm")}
    for metric in ("gain_mm", "xy_gain_mm"):
        changes = {i: new[i][metric] - old[i][metric] for i in ids}
        means = [sum(changes[i] for i in group) / len(group) for group in states.values()]
        delta[metric + "_paired"] = dict(improved_windows=sum(x > 0 for x in changes.values()),
                                         improved_initial_states=sum(x > 0 for x in means),
                                         state_mean_mm=sum(means) / len(means))
    return dict(result, aligned_minus_baseline=delta)


def _evaluations(paths, reports, cases, objects):
    """Use exactly the double-valid swaps from the two gradient evaluations."""
    result, reference = {}, None
    for name, path, replay in zip(("baseline", "aligned"), paths, reports):
        data = read_json(path)
        metrics = data["metrics"]
        g = metrics["gradient_alignment"]
        if (metrics["split"] != replay["split"] or metrics["object_pair"]["object_ids"] != list(objects)
                or g["labels"]["axes"] != "xy" or metrics["ablate_actions"]
                or any(data[k] != replay[k] for k in (
                    "checkpoint_sha256", "feature_cache_sha256", "preferences_fingerprint"))):
            raise ValueError("Gradient evaluation does not match replay: " + str(path))
        ids = {}
        for branch, group in g["by_collection_branch"].items():
            if len(group["pair_ids"]) != group["pairs"]:
                raise ValueError("Inconsistent gradient pair count")
            for pid in group["pair_ids"]:
                if pid in ids or pid not in cases or cases[pid]["collection_branch"] != branch:
                    raise ValueError("Unpaired gradient evaluation: " + pid)
                ids[pid] = branch
        identity = (data["pair_set_sha256"], g["labels"], g["eps"], ids)
        if reference is not None and identity != reference:
            raise ValueError("Scorers were evaluated on different pairs or gradient labels")
        reference = identity
        result[name] = dict(checkpoint_epoch=data["checkpoint_epoch"], paired_swaps=len(ids),
                            swap_both=g["instruction_swap"]["both_prefer_own_fraction"],
                            collection_wrong_cos=g["by_collection_branch"]["alternate"]["mean_cosine"],
                            evaluation_sha256=file_sha256(path))
    return result, set(ids)


def compare(baseline, aligned, output, *, baseline_plan=None, aligned_plan=None, phase_manifest=None,
            evaluations=None):
    baseline, aligned, output = map(Path, (baseline, aligned, output))
    if output.exists():
        raise FileExistsError(output)
    a, old, plan_a = _load(baseline, baseline_plan)
    b, new, plan_b = _load(aligned, aligned_plan)
    for key in (*ablate.PROVENANCE, "atol"):
        if key != "checkpoint_sha256" and a[key] != b[key]:
            raise ValueError("Replay settings differ: " + key)
    if a["checkpoint_sha256"] == b["checkpoint_sha256"]:
        raise ValueError("Expected two distinct scorer checkpoints")
    if old.keys() != new.keys():
        raise ValueError("Incomplete pairing: {} baseline-only and {} aligned-only IDs".format(
            len(old.keys() - new.keys()), len(new.keys() - old.keys())))
    targets = {tuple(sorted((r["target_object_id"], r["distractor_object_id"]))) for r in old.values()}
    if len(targets) != 1 or len(set(next(iter(targets)))) != 2:
        raise ValueError("Expected one pair of distinct objects")
    if phase_manifest is None and baseline.with_name("manifest.json").is_file():
        phase_manifest = baseline.with_name("manifest.json")
    phases = _phase_map(phase_manifest, a)
    if evaluations:
        gradient, valid = _evaluations(evaluations, (a, b), old, next(iter(targets)))
    common = [i for i in old if _check_pair(i, old[i], new[i], plan_a[i], plan_b[i])]
    if not common:
        raise ValueError("No complete paired windows")
    first = {i: ablate._measure(old[i], plan_a[i]) for i in common}
    second = {i: ablate._measure(new[i], plan_b[i]) for i in common}
    coverage = {"planned": len(old), "paired": len(common), "excluded": len(old) - len(common)}
    for label, cases in (("baseline", old), ("aligned", new)):
        coverage[label + "_skipped"] = dict(Counter(c["reason"] for c in cases.values() if c["status"] == "skipped"))
    print("Complete paired windows: {paired}/{planned}, excluded: {excluded}".format(**coverage))
    print("Collection  Slice        N  States   3D old>new (mm)     XY old>new (mm)    New XY vs random / swapped")
    results = {}
    for branch in ("alternate", "matched"):
        candidates = [i for i in old if old[i]["collection_branch"] == branch]
        scopes = {"all": candidates}
        if evaluations:
            scopes["label_valid"] = [i for i in candidates if i in valid]
        if phases:
            scopes["early_middle"] = [i for i in candidates if phases[i] in ablate.ACTIVE]
            scopes["near"] = [i for i in candidates if phases[i] == "near"]
        results[branch] = {}
        for scope, subset in scopes.items():
            ids = [i for i in subset if i in first]
            row = dict(planned=len(subset), paired=len(ids))
            results[branch][scope] = row
            if not ids:
                continue
            row.update(_summary(scope, ids, old, first, second))
            x, y = row["baseline"], row["aligned"]
            print(f"{branch:10} {scope:12} {len(ids):3} {y['initial_states']:6}   "
                  f"{x['gain_mm']:+.5f}>{y['gain_mm']:+.5f}   {x['xy_gain_mm']:+.5f}>{y['xy_gain_mm']:+.5f}   "
                  f"{y['xy_gain_over_random_mm']:+.5f} / {y['xy_gain_over_swap_mm']:+.5f}")
    metadata = {key: a[key] for key in (*ablate.PROVENANCE, "atol") if key != "checkpoint_sha256"}
    report = dict(schema="pick_paired_replays_v1", coverage=coverage, results=results,
                  settings=dict(metadata, guidance_axes="xy", guidance_steps=5, step_norm=.05),
                  objects=next(iter(targets)), phase_manifest_sha256=file_sha256(phase_manifest) if phases else None,
                  interpretation="Alternate means original wrong pick, matched means original correct pick. "
                  "Positive relative gains favor the collection instruction over the other object. "
                  "One vote per complete paired window, state means give each initial state equal weight. "
                  "These local five-step changes do not measure pick success.")
    for name, source in (("baseline", a), ("aligned", b)):
        report[name] = {key: source[key] for key in ("checkpoint_sha256", "replay_input_sha256")}
    if evaluations:
        report["gradient_comparison"] = gradient
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "aligned", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("baseline-plan", "aligned-plan"):
        parser.add_argument("--" + arg, type=Path, help="Defaults to the report path with a .jsonl suffix")
    parser.add_argument("--phase-manifest", type=Path, help="Defaults to manifest.json next to the baseline")
    parser.add_argument("--evaluations", type=Path, nargs=2, metavar=("FULL", "ALIGNED"),
                        help="Double-valid swap IDs from both evaluate --object-pair reports")
    compare(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
