"""Prepare and compare paired five-step pick replays from an unclipped XYZ reference.

Run in the collection environment. Only the original control sequence enters
the next recorded window. Phase schedules are offline, single-window effects.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from eval.replay_pick_guidance import DIRECT_BRANCHES, IDENTITY, V2, _commands, _guidance_mode
from pick_scorer.common import file_sha256, read_json, read_jsonl, write_json
from pick_scorer.guidance_actions import perturbations, window_rng


# Baseline, axes, strength at fixed axes, duration at fixed total budget.
CONFIGS = {
    "xyz05": ("xyz", 5, .05),
    "xy05": ("xy", 5, .05),
    "xy10": ("xy", 5, .10),
    "xy20": ("xy", 5, .20),
    "xyz10": ("xyz", 5, .10),
    "xyz20": ("xyz", 5, .20),
    "xy05_k1": ("xy", 1, .05),
    "xy05_k3": ("xy", 3, .05),
}
PHASES = ("initial", "early", "middle", "near")
ACTIVE = ("early", "middle")
PROVENANCE = ("checkpoint_sha256", "preferences_fingerprint", "feature_cache_sha256",
              "seed", "split", "xyz_limit")
SCHEMA = "pick_local_ablation_v1"


def _phases(rows, votes, phase_csv):
    """Match a comparison by both objects and window. Holdout may change the split."""
    if (votes is None) == (phase_csv is None):
        raise ValueError("Supply either --votes or --phase-csv")
    ids = {r["pair_id"]: r for r in rows}
    found = {}

    def add(pid, phase):
        if pid in found or phase not in PHASES:
            raise ValueError("Duplicate or invalid phase for " + pid)
        found[pid] = phase

    if votes is not None:
        keys = {(r["window_id"], r["target_object_id"], r["distractor_object_id"]): r for r in rows}
        with Path(votes).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                v = json.loads(line)
                if v["result"] != "accepted" or v["picked"] not in (v["a"], v["b"]):
                    continue
                rival = v["a"] if v["picked"] == v["b"] else v["b"]
                row = keys.get((v["window_id"], v["picked"], rival))
                if row is not None:
                    add(row["pair_id"], v["geometry"]["phase"])
    else:
        with Path(phase_csv).open(encoding="utf-8-sig", newline="") as stream:
            for v in csv.DictReader(stream):
                row = ids.get(v["pair_id"])
                if row is None:
                    continue
                if (v["positive_window"] != row["window_id"] or v["negative_window"] != row["window_id"]
                        or v["instruction_positive"] != row["target_prompt"]
                        or v["instruction_negative"] != row["distractor_prompt"]):
                    raise ValueError("Wrong window or instructions in phase CSV")
                add(row["pair_id"], v["positive_phase_estimate"])
    if len(found) != len(rows):
        raise ValueError("Phase coverage {}/{}. Check the original suite votes.".format(len(found), len(rows)))
    return found


def _directions(row):
    """Recover only directions proven to have retained the full reference norm."""
    if (row["schema"] != V2 or row.get("guidance_axes", "xyz") != "xyz"
            or row.get("guidance_steps", 5) != 5 or row["step_norm"] != .05):
        raise ValueError("Use the original XYZ / 5 / 0.05 replay input")
    original = np.asarray(row["actions"]["original"], dtype=float)
    _commands(row, original)
    gradients = []
    for name in ("matched", "alternate"):
        cmd = np.asarray(row["actions"][name], dtype=float)[:, :3]
        delta = cmd - original[:, :3]
        size = float(row["xyz"][name + "_norm"])
        norm = np.linalg.norm(delta)
        if not np.isfinite(size) or size < 0:
            raise ValueError("Invalid gradient norm")
        if size <= 1e-8 and norm == 0:
            gradients.append(np.zeros_like(delta))
        elif (size <= 1e-8 or abs(norm - row["step_norm"]) > 1e-10
              or np.max(np.abs(cmd)) >= row["xyz_limit"]):
            raise ValueError("Cannot recover clipped gradient for " + row["pair_id"]
                             + ". Generate directly using pick_scorer.gradient_diagnostics.")
        else:
            gradients.append(delta * (size / norm))
    return gradients


def _variant(row, gradients, name):
    axes, k, radius = CONFIGS[name]
    commands = perturbations(row["actions"]["original"], *gradients, radius, row["xyz_limit"],
                             window_rng(row["seed"], row["window_id"]), guidance_axes=axes,
                             guidance_steps=k)
    result = dict(row, actions=commands, guidance_axes=axes, guidance_steps=k, step_norm=radius)
    _commands(result, np.asarray(row["actions"]["original"]))
    return result


def _validate_report(report, name, digest, expected, provenance):
    axes, k, radius = CONFIGS[name]
    # Older v2 players executed the plan verbatim but did not echo the mask.
    # Trust the plan only after checking its hash, provenance and actual deltas.
    required = dict(provenance, schema="pick_guidance_replay_v2", validate_only=False,
                    input_schema=V2, replay_input_sha256=digest, step_norm=radius)
    legacy = "guidance_axes" not in report and "guidance_steps" not in report
    if not legacy:
        required.update(guidance_axes=axes, guidance_steps=k)
    wrong = [key for key, val in required.items() if report.get(key) != val]
    if not legacy and type(report.get("guidance_steps")) is not int and "guidance_steps" not in wrong:
        wrong.append("guidance_steps")
    if wrong:
        raise ValueError("Wrong plan, model, or replay settings for {}: {}".format(name, ", ".join(wrong)))
    if not expected:
        raise ValueError("Empty plan for " + name)
    plan_fields = dict(provenance, schema=V2, step_norm=radius)
    for pid, row in expected.items():
        if (_guidance_mode(row) != (axes, k)
                or any(row.get(key) != val for key, val in plan_fields.items())):
            raise ValueError("{}: inconsistent plan settings for {}".format(name, pid))
        _commands(row, np.asarray(row["actions"]["original"]))
    cases = {r["pair_id"]: r for r in report["cases"]}
    if len(cases) != len(report["cases"]) or cases.keys() != expected.keys():
        raise ValueError(name + " requires the full planned set. Keep pilot reports separate.")
    for pid, case in cases.items():
        ref = expected[pid]
        if any(case[key] != ref[key] for key in (*IDENTITY, "target_prompt", "distractor_prompt")):
            raise ValueError("Different paired conditions for " + pid)
        if case["collection_branch"] not in ("matched", "alternate"):
            raise ValueError("The collection instruction must be one of the compared instructions")
        if case["status"] not in ("skipped", "complete"):
            raise ValueError("Unexpected case status")
        if case["status"] == "complete":
            for branch in DIRECT_BRANCHES:
                b = case["branches"][branch]
                if not np.isfinite([b["relative_mm"], b["relative_xy_mm"], b["target_mm"],
                                    b["distractor_mm"], *b["endpoint_m"]]).all():
                    raise ValueError("Nonfinite replay measurement")
    if legacy:
        print("{}: verified legacy report against plan (axes={}, steps={})".format(name, axes, k))
    return cases


def prepare(replay_input, baseline, work_dir, votes=None, phase_csv=None, all_windows=False):
    rows = read_jsonl(replay_input)
    ids = {r["pair_id"]: r for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Expected unique, nonempty baseline pairs")
    provenance = {key: rows[0][key] for key in PROVENANCE}
    if any(r[key] != v for r in rows for key, v in provenance.items()):
        raise ValueError("Mixed reference settings")
    digest = file_sha256(replay_input)
    report = read_json(baseline)
    baseline_cases = _validate_report(report, "xyz05", digest, ids, provenance)
    if any(c["status"] != "complete" for c in baseline_cases.values()):
        raise ValueError("Expected a complete reference for all pairs")
    phases = _phases(rows, votes, phase_csv)
    directions = {r["pair_id"]: _directions(r) for r in rows}
    # Ensures both the inferred gradient and the seeded random control reproduce
    # the original export before any projection or change of scale.
    for r in rows:
        recovered = _variant(r, directions[r["pair_id"]], "xyz05")
        for key in DIRECT_BRANCHES:
            if not np.allclose(recovered["actions"][key], r["actions"][key], atol=1e-10, rtol=0):
                raise ValueError("Reference action/control mismatch for " + r["pair_id"])
    active = [r for r in rows if phases[r["pair_id"]] in ACTIVE]
    if not active:
        raise ValueError("No early or middle windows")
    root = Path(work_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a new or empty work directory")
    root.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(baseline, root / "xyz05.json")
    manifest = dict(schema=SCHEMA, provenance=provenance, phases=phases,
                    phase_source="votes" if votes else "phase_csv",
                    phase_sha256=file_sha256(votes or phase_csv), reference_sha256=file_sha256(baseline),
                    plans={})
    print("Phase counts:", dict(Counter(phases.values())))
    for name, (axes, k, radius) in CONFIGS.items():
        selected = rows if all_windows or name in ("xyz05", "xy05") else active
        path = root / (name + ".jsonl")
        if name == "xyz05":
            shutil.copyfile(replay_input, path)
        else:
            with path.open("x", encoding="utf-8") as f:
                for row in selected:
                    variant = _variant(row, directions[row["pair_id"]], name)
                    f.write(json.dumps(variant, ensure_ascii=False, allow_nan=False) + "\n")
        manifest["plans"][name] = dict(sha256=file_sha256(path), count=len(selected),
                                       guidance_axes=axes, guidance_steps=k, step_norm=radius)
        print(f"{name:10} {len(selected):4} windows  {axes}  K={k}  L2={radius:g}")
    write_json(root / "manifest.json", manifest)
    return manifest


def _measure(case, plan):
    """Always orient gains toward the instruction originally given to the policy."""
    name = case["collection_branch"]
    other = "matched" if name == "alternate" else "alternate"
    sign = -1 if name == "alternate" else 1
    b = case["branches"]
    absolute = "distractor_mm" if name == "alternate" else "target_mm"
    actions = plan["actions"]
    delta = np.asarray(actions[name]) - actions["original"]
    norm = float(np.linalg.norm(delta))
    effect = {"absolute_mm": b[name][absolute] - b["original"][absolute],
              "actual_l2": norm, "below_budget": int(norm < plan["step_norm"] - 1e-8)}
    for prefix, key in (("gain", "relative_mm"), ("xy_gain", "relative_xy_mm")):
        for label, ref in (("_mm", "original"), ("_over_random_mm", name + "_random"), ("_over_swap_mm", other)):
            effect[prefix + label] = sign * (b[name][key] - b[ref][key])
    orig = sign * b["original"]["relative_mm"]
    effect["initially_wrong"] = int(orig < 0)
    effect["flipped_to_correct"] = int(orig < 0 and sign * b[name]["relative_mm"] > 0)
    return effect


def _group_stats(label, subset, cases, measures, enabled):
    # In a timing schedule an inactive window executes the original action.
    # Keep these zero gains in the denominator, unlike a phase-only slice.
    used = [i for i in subset if i in enabled]
    groups = {}
    for i in subset:
        groups.setdefault(cases[i]["split_group_id"], []).append(i)
    gains = {i: measures[i]["gain_mm"] if i in enabled else 0. for i in subset}
    per_state = [sum(gains[i] for i in ids) / len(ids) for ids in groups.values()]
    result = dict(scope=label, windows=len(subset), active_windows=len(used),
                  trajectories=len({(cases[i]["source_id"], cases[i]["trajectory_id"]) for i in subset}),
                  initial_states=len(groups), positive_initial_states=sum(x > 0 for x in per_state),
                  state_mean_mm=float(np.mean(per_state)), improved_windows=sum(x > 0 for x in gains.values()))
    for key in next(iter(measures.values())):
        if key in ("below_budget", "flipped_to_correct"):
            result[key] = sum(measures[i][key] for i in used)
        elif key == "initially_wrong":
            result[key] = sum(measures[i][key] for i in subset)
        else:
            result[key] = sum(measures[i][key] for i in used) / len(subset)
    return result


def _read_runs(root, manifest):
    if (manifest["schema"] != SCHEMA or set(manifest["plans"]) != set(CONFIGS)
            or file_sha256(root / "xyz05.json") != manifest["reference_sha256"]):
        raise ValueError("Inconsistent baseline or manifest")
    cases, measures = {}, {}
    for name in CONFIGS:
        path = root / (name + ".json")
        if not path.exists():
            continue
        plan = root / (name + ".jsonl")
        digest = file_sha256(plan)
        if digest != manifest["plans"][name]["sha256"]:
            raise ValueError("Plan changed for " + name)
        rows = read_jsonl(plan)
        expected = {r["pair_id"]: r for r in rows}
        if len(rows) != len(expected) or len(expected) != manifest["plans"][name]["count"]:
            raise ValueError("Wrong pair count for " + name)
        cases[name] = _validate_report(read_json(path), name, digest, expected, manifest["provenance"])
        measures[name] = {}
        for pid, case in cases[name].items():
            ref = cases["xyz05"][pid]
            if ref["status"] != "complete" or case["collection_prompt"] != ref["collection_prompt"] or (
                    case["collection_branch"] != ref["collection_branch"]):
                raise ValueError("Inconsistent original instruction or reference")
            if case["status"] == "complete":
                a, b = case["branches"]["original"], ref["branches"]["original"]
                if (not np.allclose(a["endpoint_m"], b["endpoint_m"], rtol=0, atol=1e-5)
                        or any(abs(a[k] - b[k]) > .05 for k in ("relative_mm", "relative_xy_mm"))):
                    raise ValueError("Baseline replay changed for " + pid)
                measures[name][pid] = _measure(case, expected[pid])
        print("{} complete {}/{}".format(name, len(measures[name]), len(expected)))
    return cases, measures


def summarize(work_dir):
    root = Path(work_dir)
    manifest = read_json(root / "manifest.json")
    runs, values = _read_runs(root, manifest)
    phases, ref = manifest["phases"], runs["xyz05"]
    if set(phases) != set(ref):
        raise ValueError("Reference phases do not match replay")
    pending = [name for name in CONFIGS if name not in runs]
    if pending:
        print("Partial report. Pending:", ", ".join(pending))
    # Compare on the identical successful pairs, independently for full-window
    # timing and the smaller early+middle factorial experiment.
    full = [name for name in runs if runs[name].keys() == ref.keys()]
    results = []
    for pool, names in (("timing", full), ("factor", list(runs))):
        ids = [i for i in ref if (pool == "timing" or phases[i] in ACTIVE)
               and all(i in values[n] for n in names)]
        if not ids:
            raise ValueError("No complete shared windows for " + pool)
        for name in names:
            axes, k, l2 = CONFIGS[name]
            for branch in ("alternate", "matched"):
                subset = [i for i in ids if ref[i]["collection_branch"] == branch]
                if not subset:
                    continue
                scopes = {"early_middle": (subset, set(subset))}
                if pool == "timing":
                    scopes = {"all": (subset, set(subset))}
                    for label in (*PHASES, "early_middle"):
                        active = {i for i in subset if (phases[i] in ACTIVE if label == "early_middle"
                                                       else phases[i] == label)}
                        if active:
                            scopes["only_" + label] = (subset, active)
                            scopes["within_" + label] = ([i for i in subset if i in active], active)
                for label, (sample, active) in scopes.items():
                    metrics = _group_stats(label, sample, ref, values[name], active)
                    row = dict(pool=pool, config=name, axes=axes, k=k, step_norm=l2,
                               collection_branch=branch, **metrics)
                    for base in ("xyz05", "xy05"):
                        row["vs_" + base + "_mm"] = (
                            sum(values[name][i]["gain_mm"] - values[base][i]["gain_mm"]
                                for i in sample if i in active) / len(sample) if base in names else None)
                    results.append(row)
    print("Original wrong picks | config scope active/total  gain_mm  vs_random  vs_swapped  XY_gain")
    for r in results:
        if r["collection_branch"] == "alternate" and not r["scope"].startswith("within_"):
            print("{config:10} {scope:18} {active_windows:4}/{windows:<4} {gain_mm:+.5f} "
                  "{gain_over_random_mm:+.5f} {gain_over_swap_mm:+.5f} {xy_gain_mm:+.5f}".format(**r))
    write_json(root / "summary.json", dict(pending=pending, results=results,
               completed={key: len(val) for key, val in values.items()}))
    with (root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        table = csv.DictWriter(f, fieldnames=list(results[0]))
        table.writeheader()
        table.writerows(results)
    print("Paired results:", root / "summary.csv")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    plan = sub.add_parser("prepare")
    for arg in ("replay-input", "baseline", "work-dir"):
        plan.add_argument("--" + arg, type=Path, required=True)
    source = plan.add_mutually_exclusive_group(required=True)
    source.add_argument("--votes", type=Path, help="Original suite's vlm_votes.jsonl with geometry.phase")
    source.add_argument("--phase-csv", type=Path, help="Prior per-pair analysis CSV with positive_phase_estimate")
    plan.add_argument("--all-windows", action="store_true", help="Replay all phases for every setting")
    plan.set_defaults(func=prepare)
    summary = sub.add_parser("summarize")
    summary.add_argument("--work-dir", type=Path, required=True)
    summary.set_defaults(func=summarize)
    args = vars(parser.parse_args(argv))
    args.pop("func")(**args)


if __name__ == "__main__":
    main()
