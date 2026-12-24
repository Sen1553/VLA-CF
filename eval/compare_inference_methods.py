"""Compare complete, matched CAG/PSG run directories from eval.main_cf."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(directories, reduction="pooled"):
    """Keep the evaluator's denominators and reject mismatched sets instead of silently dropping trials."""
    reference = None
    noises = {}
    rows = []
    for directory in directories:
        config = read(directory / "run_config.json")
        settings = config["inference_settings"]
        args = config["args"]
        summary = read(directory / "metrics_summary.json")
        counts = summary["pooled"]["counts"]
        catalog = read(directory / "evaluation_catalog.json")
        n_tasks = (
            args["num_tasks"]
            if args["num_tasks"] is not None
            else len(catalog["tasks"]) - args["starting_task_id"]
        )
        expected = {
            (task, state)
            for task in range(args["starting_task_id"], args["starting_task_id"] + n_tasks)
            for state in range(args["init_state_start"], args["init_state_start"] + args["num_trials_per_task"])
        }
        episodes = {}
        for path in (directory / "trajectories").glob("*.json"):
            ep = read(path)
            record = ep["inference_method"]
            key = ep["task_id"], ep["episode_index"]
            if key in episodes or record["method"] != settings["method"]:
                raise ValueError(f"Duplicate episode or mismatched method in {path}")
            episodes[key] = (
                record["initial_state_sha256"],
                ep["sent_prompt"],
                ep["conditions"],
                ep["max_steps"],
                ep["status"],
                ep["touch_valid"],
            )
            if ep["status"] == "valid" and [q["step"] for q in record["queries"]] != list(
                range(0, len(ep["steps"]), args["replan_steps"])
            ):
                raise ValueError(f"Inconsistent replan steps in {path}")
            for query in record["queries"]:
                query_id = key + (query["step"],)
                digest = query["noise_sha256"]
                if noises.setdefault(query_id, digest) != digest:
                    raise ValueError(f"Different noise for task, state and step {query_id} in {path}")
        if (
            episodes.keys() != expected
            or counts["attempted"] != len(expected)
            or not counts["valid"]
            or counts["valid"] != summary["grasp"]["pooled"]["valid"]
        ):
            raise ValueError(f"Incomplete run or no valid episodes in {directory}")
        protocol = (
            summary["suite"],
            summary["protocol"],
            settings["catalog_sha256"],
            settings["policy_seed"],
            config["server_metadata"]["checkpoint"],
            settings.get("renderer"),
            args["seed"],
            args["resize_size"],
            args["num_steps_wait"],
            args["replan_steps"],
            episodes,
        )
        if reference is not None and protocol != reference:
            raise ValueError(f"Different evaluation settings, tasks, states or valid episodes in {directory}")
        reference = protocol
        grasp = summary["grasp"][reduction]
        following, deviation = summary[reduction]["following"], summary[reduction]["deviation"]
        rows.append(
            (
                settings["tag"],
                f"{counts['valid']}/{counts['attempted']}",
                grasp["reach_rate"],
                grasp["correct_first_pick_rate"],
                following["success_rate"],
                deviation["success_rate"],
                deviation["original_training"]["success_rate"],
                following["touch_rate"],
                deviation["touch_rate_sum"],
            )
        )
    return reference[0], rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--reduction", choices=["pooled", "macro"], default="pooled")
    args = parser.parse_args()
    try:
        suite, rows = compare(args.runs, args.reduction)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(suite, args.reduction)
    print("Method\tValid\tReach\tFirst Pick\tFollowing\tDeviation\tOriginal\tFollow Touch\tDeviation Touch Sum")
    for name, valid, *rates in rows:
        print(name, valid, *["N/A" if rate is None else f"{rate:.1%}" for rate in rates], sep="\t")


if __name__ == "__main__":
    main()
