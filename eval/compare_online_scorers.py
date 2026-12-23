"""Compare two Scorers on paired pi0.5 rollouts, counting the shared control once."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from eval.collect_pick_data import guidance_query_key
from eval.summarize_online_guidance import load_pairs, read
from pick_scorer.common import file_sha256


def _protocol(baseline, guided):
    for arm, (log, prompt, steps) in zip(("baseline", "guided"), (baseline, guided)):
        if log["arm"] != arm or not prompt or len(steps) < 5:
            raise ValueError("Missing prompt, wrong arm or incomplete first action chunk")
        stop = log["stop_step"]
        limit = log.get("guidance_max_steps", 0)
        for q in log["queries"]:
            step = q["step"]
            enabled = arm == "guided" and (stop is None or step <= stop) and (not limit or step < limit)
            if (q["guidance_query_key"] != guidance_query_key(log["split_group_id"], 0, step)
                    or q["guidance_enabled"] != enabled):
                raise ValueError("Incorrect sampling key or online guidance flag")
    log, prompt, steps = baseline
    commands = json.dumps([s["action"] for s in steps], allow_nan=False, separators=(",", ":"))
    return dict(split_group_id=log["split_group_id"], prompt=prompt,
                baseline_actions_sha256=hashlib.sha256(commands.encode()).hexdigest())


def _load(root, checkpoint):
    rows, excluded, settings = load_pairs([Path(root)], pair_details=_protocol)
    if excluded:
        raise ValueError(f"{root}: {excluded} excluded pairs. Check invalid starts or rollout errors first.")
    if settings["scorer_sha256"] != file_sha256(checkpoint):
        raise ValueError("Scorer checkpoint does not match " + str(root))
    # Model directory names, network endpoints and batching can differ.
    configs = []
    for report in {r["report"] for r in rows}:
        path = Path(report)
        for arm, run in read(path)["directories"].items():
            cfg = read(path.parent.parent / Path(run).name / "run_config.json")
            args = cfg["args"]
            if (args["guidance_arm"] != arm or cfg["online_settings"] != settings
                    or args.get("guidance_max_steps", 0) != settings.get("guidance_max_steps", 0)
                    or cfg["server_metadata"]["guidance_strength"] != settings["guidance_strength"]
                    or cfg["server_metadata"]["scorer_sha256"] != settings["scorer_sha256"]):
                raise ValueError("Run configuration disagrees with " + report)
            configs.append(dict(protocol=cfg["evaluation_protocol"], modality=cfg["input_modality"],
                                policy=cfg["server_metadata"]["training_config"],
                                **{k: args[k] for k in ("seed", "replan_steps", "num_steps_wait",
                                                       "resize_size", "guidance_stop", "use_custom_conditions",
                                                       "hide_grasped_object")}))
    if any(c != configs[0] for c in configs):
        raise ValueError("Different evaluation settings within " + str(root))
    keyed = {(r["suite"], r["task_id"], r["init_state_id"]): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError("Repeated initial state ID in " + str(root))
    return keyed, configs[0], settings


def _rates(rows, arm):
    counts = Counter(r[arm] for r in rows)
    return dict(episodes=len(rows), correct=counts["correct"], wrong=counts["wrong"],
                no_pick=counts["no_pick"], ambiguous=counts["ambiguous"],
                correct_first_pick_rate=counts["correct"] / len(rows),
                following_success_rate=sum(r[arm + "_success"] for r in rows) / len(rows))


def _change(rows, before, after):
    transitions = Counter(r[before] + "_to_" + r[after] for r in rows)
    rates = [_rates(rows, arm) for arm in (before, after)]
    return dict(pick_delta_pp=100 * (rates[1]["correct_first_pick_rate"] - rates[0]["correct_first_pick_rate"]),
                place_delta_pp=100 * (rates[1]["following_success_rate"] - rates[0]["following_success_rate"]),
                wrong_to_correct=transitions["wrong_to_correct"], correct_to_wrong=transitions["correct_to_wrong"],
                transitions=dict(transitions))


def compare(full, aligned, full_checkpoint, aligned_checkpoint):
    left, config, old = _load(full, full_checkpoint)
    right, other, new = _load(aligned, aligned_checkpoint)
    if old["scorer_sha256"] == new["scorer_sha256"]:
        raise ValueError("Both servers used the same Scorer")
    if config != other or dict(old, scorer_sha256=new["scorer_sha256"]) != new:
        raise ValueError("Different simulator or guidance settings")
    if left.keys() != right.keys() or len({k[:2] for k in left}) != 1:
        raise ValueError("Choose one task and exactly the same initial states for both Scorers")
    rows = []
    for key in sorted(left):
        x, y = left[key], right[key]
        if any(x[k] != y[k] for k in ("target", "protocol", "baseline", "baseline_object", "baseline_success")):
            raise ValueError(f"{key}: state, prompt, baseline actions or outcomes differ. No pooled control.")
        row = {k: x[k] for k in ("suite", "task_id", "init_state_id", "target", "baseline",
                                  "baseline_object", "baseline_success", "protocol")}
        for name, result in (("full", x), ("aligned", y)):
            for suffix in ("", "_success", "_object"):
                row[name + suffix] = result["guided" + suffix]
            row[name + "_first5_xy_l2"] = result["first5_xy_l2"]
        rows.append(row)
    return dict(schema="pick_online_scorers_v1", config=config, settings=dict(full=old, aligned=new),
                initial_states=len(rows), arms={k: _rates(rows, k) for k in ("baseline", "full", "aligned")},
                comparisons={a + "_to_" + b: _change(rows, a, b) for a, b in (
                    ("baseline", "full"), ("baseline", "aligned"), ("full", "aligned"))}, episodes=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("full", "aligned", "full-checkpoint", "aligned-checkpoint", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    report = compare(**args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    print("Identical unassisted controls verified. Paired initial states:", report["initial_states"])
    for name, arm in report["arms"].items():
        print(("{:<9} pick={correct}/{episodes} ({correct_first_pick_rate:.1%})  wrong={wrong}  "
               "no_pick={no_pick}  ambiguous={ambiguous}  place={following_success_rate:.1%}").format(name, **arm))
    for name, change in report["comparisons"].items():
        print(("{:<20} pick={pick_delta_pp:+.1f}pp  place={place_delta_pp:+.1f}pp  "
               "wrong->correct={wrong_to_correct}  correct->wrong={correct_to_wrong}").format(name, **change))
    print("Saved:", output)


if __name__ == "__main__":
    main()
