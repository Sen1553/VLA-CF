"""Paired CF19 wrong-pick diagnostics. Only export needs JAX, only replay needs LIBERO.

The observed pick is the positive side of each swap. The *negative* side
names the requested object, so use its own score gradient without negation.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from eval import pick_jacobian_replay as probes
from eval import replay_pick_guidance as player
from eval.pick_action_windows import _text
from pick_scorer.alignment import GradientLabels
from pick_scorer.cache import FeatureCache, pair_batch
from pick_scorer.common import file_sha256, preference_fingerprint, read_json, write_json
from pick_scorer.data import PairIndex
from pick_scorer.guidance_actions import perturbations, window_rng


MODELS = ("full", "aligned")
SCHEMA = "cf19_wrong_pick_xy_v1"


def _targets():
    root = Path(__file__).resolve().parents[1] / "libero/libero/conditions/metadata"
    return {key: row["following_condition"].split()[1]
            for suite in probes.SUITES
            for key, row in read_json(root / ("libero_cf_" + suite + ".json"))["tasks"].items()}


def _select(index, labels):
    targets, selected, seen = _targets(), [], set()
    for i, pair in enumerate(index.pair_rows):
        if pair["pair_type"] != "instruction_swap":
            continue
        picked, requested = (index.matches[pair[key + "_match_id"]] for key in ("positive", "negative"))
        wid = picked["window_id"]
        window = index.windows[wid]
        task = window["task_key"]
        if (requested["scoring_object_id"] != targets[task]
                or not all(labels.valid[labels.row[m["match_id"]]] for m in (picked, requested))):
            continue
        if (requested["window_id"] != wid or window["trajectory_picked_object_id"] != picked["scoring_object_id"]
                or picked["scoring_object_id"] == targets[task] or wid in seen):
            raise ValueError("Expected a unique wrong-pick swap for " + wid)
        seen.add(wid)
        row = {k: window[k] for k in ("source_id", "trajectory_id", "window_start", "split_group_id",
                                      "collection_prompt", "task_key")}
        row.update(task=probes._suite(task) + task.split("/")[1][:2], window_id=wid, pair_id=pair["pair_id"],
                   target_object_id=picked["scoring_object_id"], distractor_object_id=targets[task],
                   target_prompt=picked["scoring_prompt"], distractor_prompt=requested["scoring_prompt"],
                   requested_match_id=requested["match_id"])
        row["exact_prompt"] = player._collection_branch(row, row["collection_prompt"]) == "alternate"
        selected.append((i, row))
    return sorted(selected, key=lambda x: tuple(x[1][k] for k in ("task", "source_id", "trajectory_id", "window_start")))


def _check_models(models, cache, labels):
    full, aligned = [models[k].metadata for k in MODELS]
    for meta in (full, aligned):
        cfg = meta["model_config"]
        if (meta["preferences_fingerprint"] != cache.fingerprint or meta["encoder"] != cache.encoder_metadata
                or meta["training_cache_sha256"] != cache.sha256 or cfg["state_mode"] != "none"
                or cfg["action_mode"] != "full" or cfg["horizon"] != 5):
            raise ValueError("Expected two action-only heads with the same frozen context cache and indices")
    train = dict(aligned["training_config"])
    alignment = train.pop("gradient_alignment", {})
    if (train != full["training_config"] or full["model_config"] != aligned["model_config"]
            or full["normalization"] != aligned["normalization"] or alignment.get("weight", 0) <= 0
            or alignment.get("labels_sha256") != labels.sha256 or labels.identity["axes"] != "xy"
            or labels.identity["settings"]["phase"] != "approach"):
        raise ValueError("Check Full/Aligned order, shared configuration and Aligned XY approach labels")


def export(work_dir, preferences_dir, features, gradient_labels, full, aligned, *,
           step_norm=.05, seed=7, batch_size=16, atol=1e-5, expected_count=None):
    if (work_dir / "plan.json").exists() or (work_dir / "cases").exists():
        raise FileExistsError("Choose a fresh --work-dir or resume with replay")
    if not 0 < step_norm <= 1 or seed < 0 or batch_size < 1 or not np.isfinite(atol) or atol < 0:
        raise ValueError("Check step-norm, seed, batch-size and atol")
    from pick_scorer.inference import PickScorer

    index = PairIndex(preferences_dir, "validation")
    cache = FeatureCache(features, preferences_dir)
    labels = GradientLabels(gradient_labels, cache)
    coverage = labels.require_index(index, cache)
    selected = _select(index, labels)
    rows = [row for _, row in selected]
    if not rows or (expected_count is not None and len(rows) != expected_count):
        raise ValueError("Found {} wrong-pick windows, expected {}. Check this run's indices and labels."
                         .format(len(rows), expected_count or "at least one"))
    mismatch = Counter(r["task"] for r in rows if not r["exact_prompt"])
    print("Instance matches: {} / exact prompt: {} / text mismatch: {}".format(
        len(rows), len(rows) - sum(mismatch.values()), dict(mismatch)), flush=True)
    paths = dict(full=full, aligned=aligned)
    hashes = {k: file_sha256(p) for k, p in paths.items()}
    models = {k: PickScorer(p) for k, p in paths.items()}
    _check_models(models, cache, labels)
    for start in range(0, len(rows), batch_size):
        positions = [i for i, _ in selected[start:start + batch_size]]
        n = len(positions)
        batch, _ = pair_batch(index, cache, positions + [positions[-1]] * (batch_size - n))
        for key in ("state", "actions"):
            if not np.array_equal(batch[key][:batch_size], batch[key][batch_size:]):
                raise ValueError("Swap sides differ in " + key)
        for name, model in models.items():
            gradients = np.asarray(model.action_gradient(batch["context"], batch["context_mask"],
                                                         batch["state"], batch["actions"]), dtype=float)
            if not np.isfinite(gradients).all():
                raise FloatingPointError("Nonfinite action gradient")
            for i, row in enumerate(rows[start:start + n]):
                row["actions"] = batch["actions"][i].tolist()
                g = gradients[i + batch_size, :, :2]
                d = labels.target[labels.row[row["requested_match_id"]]]
                row[name] = dict(requested=g.tolist(), swapped=gradients[i, :, :2].tolist(),
                                 cosine=float(np.clip(np.vdot(g, d) / max(1e-6, np.linalg.norm(g)), -1, 1)))
        print("Exported {}/{}".format(start + n, len(rows)), flush=True)
    if (hashes != {k: file_sha256(p) for k, p in paths.items()} or labels.sha256 != file_sha256(gradient_labels)
            or cache.fingerprint != preference_fingerprint(preferences_dir)):
        raise ValueError("Checkpoint, labels or preferences changed during export")
    plan = dict(schema=SCHEMA, split="validation", preferences_dir=str(preferences_dir.resolve()),
                preferences_fingerprint=cache.fingerprint, feature_cache_sha256=cache.sha256,
                labels=labels.identity, coverage=coverage, checkpoint_sha256=hashes,
                step_norm=step_norm, seed=seed, atol=atol, text_mismatches=dict(mismatch), rows=rows)
    probes._save(work_dir / "plan.json", plan)
    print("Plan:", work_dir / "plan.json")


def _commands(plan, row, recorded):
    # Preserve the recorded double precision baseline. Use the same random
    # draw for both models, scaled to their realized step lengths after clipping.
    branches = {"original": recorded}
    for model in MODELS:
        gradients = [np.pad(np.asarray(row[model][k]), ((0, 0), (0, 1))) for k in ("swapped", "requested")]
        variants = perturbations(row["actions"], *gradients, plan["step_norm"], 1.,
                                 window_rng(plan["seed"], row["window_id"]), guidance_axes="xy")
        checked = player._commands(dict(schema=player.V2, step_norm=plan["step_norm"], xyz_limit=1.,
                                       guidance_axes="xy", guidance_steps=5, actions=variants), recorded)
        branches[model] = checked["alternate"]
        branches[model + "_random"] = checked["alternate_random"]
        branches[model + "_swapped"] = checked["matched"]
    return branches


def _measure(row, data, results, model):
    # player._run_branch returns picked minus requested progress. Negate
    # the *metric* to report a gain toward the requested object.
    guided = results[model]
    goal = data["goals"][1, :2]
    def distance(k):
        return float(np.linalg.norm(goal - np.asarray(results[k]["endpoint_m"])[:2])) * 1000

    out = dict(cosine=row[model]["cosine"], xy_distance_mm=distance(model),
               original_xy_distance_mm=distance("original"),
               step_l2=float(np.linalg.norm(data["branches"][model] - data["branches"]["original"])))
    for key, suffix in (("original", "gain"), (model + "_random", "vs_random"), (model + "_swapped", "vs_swapped")):
        out["relative_xy_" + suffix + "_mm"] = results[key]["relative_xy_mm"] - guided["relative_xy_mm"]
        out["absolute_xy_" + suffix + "_mm"] = distance(key) - distance(model)
        out["absolute_3d_" + suffix + "_mm"] = guided["distractor_mm"] - results[key]["distractor_mm"]
    out["positive_xy"] = float(out["relative_xy_gain_mm"] > 0)
    return out


def _load(work_dir):
    plan = probes._load(work_dir / "plan.json")
    if plan["schema"] != SCHEMA or plan["split"] != "validation":
        raise ValueError("Unsupported CF19 replay plan")
    return plan, probes._digest(plan)


def _path(work_dir, row):
    return work_dir / "cases" / row["task"] / (row["pair_id"] + ".json")


def replay(work_dir, *, task=None, limit=0, retry_skipped=False, check=False, env_factory=player._make_env):
    plan, digest = _load(work_dir)
    pref = Path(plan["preferences_dir"])
    if preference_fingerprint(pref) != plan["preferences_fingerprint"]:
        raise ValueError("Preference inputs changed since export")
    rows = [r for r in plan["rows"] if task is None or r["task"] == task]
    if not rows or limit < 0:
        raise ValueError("Expected a planned task such as object09 and nonnegative --limit")
    targets = _targets()
    index = PairIndex(pref, "validation")
    env, current, done = None, None, 0
    verified, counts = set(), Counter()
    try:
        for row in rows:
            path = _path(work_dir, row)
            if path.exists() and not check:
                status = probes._read_case(path, row, digest)["status"]
                if status == "complete" or not retry_skipped:
                    counts["cached_" + status] += 1
                    continue
            if limit and done >= limit:
                counts["pending"] += 1
                continue
            sid, wid = row["source_id"], row["window_id"]
            if sid not in verified:
                probes._verify_file(index, sid)
                verified.add(sid)
            with h5py.File(index.source_paths[sid], "r") as handle:
                group = handle["data/" + row["trajectory_id"]]
                if (_text(group.attrs["task_key"]) != row["task_key"]
                        or _text(group.attrs["collection_prompt"]) != row["collection_prompt"]
                        or _text(group.attrs["requested_object_id"]) != row["distractor_object_id"]
                        or targets[row["task_key"]] != row["distractor_object_id"]):
                    raise ValueError("Wrong collection task, prompt or requested instance for " + wid)
                data, recorded = player._recording(group, index.windows[wid], row)
                data["branches"] = _commands(plan, row, recorded)
                done += 1
                if check:
                    counts["validated"] += 1
                    continue
                config = json.loads(handle.attrs["config_json"])
                key = sid, row["task_key"]
                if key != current:
                    if env is not None:
                        env.close()
                        env = None
                    env = env_factory(group, config)
                    current = key
                case = dict(plan_id=digest, window_id=wid, pair_id=row["pair_id"],
                            task=row["task"], split_group_id=row["split_group_id"], exact_prompt=row["exact_prompt"])
                results = {}
                try:
                    for name in data["branches"]:
                        results[name] = player._run_branch(env, group, config, data, name, plan["atol"])
                except player.ReplayMismatch as ex:
                    case.update(status="skipped", reason=str(ex), branch=name)
                else:
                    case.update(status="complete", branches=results,
                                metrics={m: _measure(row, data, results, m) for m in MODELS})
                probes._save(path, case)
                counts[case["status"]] += 1
                print("[{}/{}] {} {} {} {}".format(sum(counts.values()), len(rows), row["task"], wid,
                                                  case["status"], case.get("reason", "")), flush=True)
    finally:
        if env is not None:
            env.close()
    print("Windows:", len(rows), dict(counts), "text mismatches:", sum(not r["exact_prompt"] for r in rows))
    if counts["skipped"] and not counts["complete"] and not counts["cached_complete"]:
        raise RuntimeError("No complete replays. Inspect cases before resuming with --retry-skipped")
    return dict(counts)


def _mean(cases):
    return {model: {key: float(np.mean([c["metrics"][model][key] for c in cases]))
                    for key in cases[0]["metrics"][model]} for model in MODELS}


def _stats(cases):
    valid = [c for c in cases if c["status"] == "complete"]
    groups = defaultdict(list)
    for c in valid:
        groups[c["split_group_id"]].append(c)
    result = dict(requested=len(cases), complete=len(valid), initial_states=len(groups),
                  skipped=dict(Counter(c["reason"] for c in cases if c["status"] == "skipped")),
                  pending=sum(c["status"] == "pending" for c in cases))
    if valid:
        by_group = {k: _mean(v) for k, v in groups.items()}
        result.update(window_mean=_mean(valid), by_initial_state=by_group,
                      state_mean=_mean([{"metrics": m} for m in by_group.values()]))
        for key in ("window_mean", "state_mean"):
            values = result[key]
            values["aligned_minus_full"] = {k: v - values["full"][k] for k, v in values["aligned"].items()}
    return result


def summary(work_dir, *, allow_partial=False):
    plan, digest = _load(work_dir)
    cases = []
    for row in plan["rows"]:
        path = _path(work_dir, row)
        c = probes._read_case(path, row, digest) if path.exists() else dict(status="pending")
        cases.append(dict(c, task=row["task"], exact_prompt=row["exact_prompt"]))
    pending = sum(c["status"] == "pending" for c in cases)
    if pending and not allow_partial:
        raise ValueError("{} pending. Resume replay or inspect with --allow-partial".format(pending))
    report = dict(plan_id=digest, partial=bool(pending), text_mismatches=plan["text_mismatches"],
                  step_norm=plan["step_norm"], seed=plan["seed"], checkpoint_sha256=plan["checkpoint_sha256"],
                  instance_matched=_stats(cases), by_task={})
    exact = [c for c in cases if c["exact_prompt"]]
    report["overall"] = _stats(exact)
    for task in sorted({c["task"] for c in cases}):
        report["by_task"][task] = _stats([c for c in exact if c["task"] == task])
    print("Exact collection prompts only. Text mismatches excluded:", plan["text_mismatches"])
    print("Task        done/total  states   cos F/A   relative XY gain F/A    A-random  A-swapped  A-absXY (mm)")
    records = []
    for task, stats in list(report["by_task"].items()) + [("overall", report["overall"])]:
        line = "{:10} {:>5}/{:<5} {:>5}".format(task, stats["complete"], stats["requested"], stats["initial_states"])
        if stats["complete"]:
            f, a = [stats["window_mean"][k] for k in MODELS]
            line += "  {:+.3f}/{:+.3f}   {:+.4f}/{:+.4f}   {:+.4f}   {:+.4f}   {:+.4f}".format(
                f["cosine"], a["cosine"], f["relative_xy_gain_mm"], a["relative_xy_gain_mm"],
                a["relative_xy_vs_random_mm"], a["relative_xy_vs_swapped_mm"], a["absolute_xy_gain_mm"])
        print(line, "skipped", stats["skipped"], "pending", stats["pending"])
        for weighting in ("window_mean", "state_mean"):
            for model, metrics in stats.get(weighting, {}).items():
                records.append(dict(task=task, weighting=weighting, model=model, complete=stats["complete"],
                                    states=stats["initial_states"], **metrics))
    stem = "partial" if pending else "summary"
    write_json(work_dir / (stem + ".json"), report)
    if records:
        with (work_dir / (stem + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    elif not pending:
        raise ValueError("No complete exact-prompt pairs. Inspect summary.json and the recorded prompts.")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "check", "replay", "summary"):
        p = commands.add_parser(name)
        p.add_argument("--work-dir", type=Path, required=True)
        if name == "export":
            for arg in ("preferences-dir", "features", "gradient-labels", "full", "aligned"):
                p.add_argument("--" + arg, type=Path, required=True)
            p.add_argument("--seed", type=int, default=7)
            p.add_argument("--step-norm", type=float, default=.05)
            p.add_argument("--batch-size", type=int, default=16)
            p.add_argument("--atol", type=float, default=1e-5)
            p.add_argument("--expected-count", type=int)
        elif name in ("check", "replay"):
            p.add_argument("--task")
            p.add_argument("--limit", type=int, default=0)
            if name == "replay":
                p.add_argument("--retry-skipped", action="store_true")
        else:
            p.add_argument("--allow-partial", action="store_true")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command in ("check", "replay"):
        replay(check=command == "check", **args)
    elif command == "export":
        export(**args)
    else:
        summary(**args)


if __name__ == "__main__":
    main()
