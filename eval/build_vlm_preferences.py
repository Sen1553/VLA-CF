"""Plan, annotate, and build pairwise VLM pick preferences from existing V2 data.

Run each stage separately. Only the explicit label command sends images.
See eval/build_vlm_preferences.md for examples and the privacy boundary.
"""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import tempfile

if __package__:
    from .pick_preference_dataset import PreferenceDataset
    from .pick_preference_pairs import build_pairs
    from .pick_vlm_api import make_payload, request_vote
    from .pick_vlm_plan import (VERSION, digest, load_frames, load_reference, original, plan_requests,
                                relative, write_json, write_review)
else:
    from pick_preference_dataset import PreferenceDataset
    from pick_preference_pairs import build_pairs
    from pick_vlm_api import make_payload, request_vote
    from pick_vlm_plan import (VERSION, digest, load_frames, load_reference, original, plan_requests,
                               relative, write_json, write_review)


def _read(path):
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def _plan(work):
    plan = _read(work / "plan.json")
    ids = [j["id"] for j in plan["jobs"]]
    modes = plan["modes"]
    if (plan["version"] != VERSION or not ids or len(set(ids)) != len(ids)
            or any(not re.fullmatch("[0-9a-f]{64}", key) for key in ids)
            or any(("reference" in j) != plan.get("mark_candidates", False) for j in plan["jobs"])
            or any(("inventory" in j) != plan.get("scene_inventory", False) for j in plan["jobs"])
            or not modes or modes[0] != "motion" or len(modes) != len(set(modes))
            or set(modes) - {"motion", "reverse", "start"}):
        raise ValueError("Invalid plan or plan version")
    return plan


def _payload(model, job, frames, mode, reference=None):
    a, b = job["prompt_a"], job["prompt_b"]
    if mode == "reverse":
        a, b = b, a
    # Marker 1 is assigned to the shuffled primary A. The reference never changes
    # during the order check. Swap both the prompts and their marker mappings.
    return make_payload(model, a, b, frames, mode="start" if mode == "start" else "motion",
                        reference=reference, marker_a=2 if mode == "reverse" else 1, inventory=job.get("inventory"))


def _check_vote(vote):
    if (not isinstance(vote, dict) or set(vote) != {"choice", "reason"}
            or vote["choice"] not in ("A", "B", "tie", "unknown") or not isinstance(vote["reason"], str)
            or not 1 <= len(vote["reason"].strip()) <= 1024):
        raise ValueError("Invalid vote. Never treat an API error as a preference.")
    return vote


def _read_vote(path, signature):
    row = _read(path)
    if row["signature"] != signature:
        raise ValueError("Cached vote does not match this job, model or prompt. Use a new work directory.")
    return _check_vote(row["vote"])


def _requests(work, plan, session):
    for job in plan["jobs"]:
        frames = load_frames(work, job)
        reference = load_reference(work, job)
        for mode in plan["modes"]:
            payload = _payload(session["model"], job, frames, mode, reference)
            signature = digest([session, job["id"], mode, payload])
            path = work / "votes" / (job["id"] + "_" + mode + ".json")
            yield job, mode, path, signature, payload


def label(args):
    work = args.work_dir.resolve()
    plan = _plan(work)
    if not plan.get("scene_inventory"):
        print("Legacy plan without scene inventory. Run plan in a new directory to include object counts.")
    api_key = os.environ.get("VLM_API_KEY", "").strip()
    if not args.endpoint or not args.model or not api_key:
        raise ValueError("Set VLM_ENDPOINT (full chat/completions URL), VLM_MODEL and VLM_API_KEY")
    if args.max_requests is not None and args.max_requests < 1:
        raise ValueError("--max-requests must be positive")
    # Never save the endpoint, token, authorization header, or raw provider response.
    session = {"plan_hash": digest(plan), "model": args.model, "endpoint_hash": digest(args.endpoint)}
    path = work / "session.json"
    if path.exists() and any((work / "votes").glob("*.json")):
        if _read(path) != session:
            raise ValueError("Plan, model or endpoint changed. Use a new work directory.")
    else:
        # A typo in the endpoint/model may cause the very first call to fail.
        # Do not lock users into that configuration until a vote exists.
        with path.open("w", encoding="utf-8") as stream:
            json.dump(session, stream)
    (work / "votes").mkdir(exist_ok=True)
    total = len(plan["jobs"]) * len(plan["modes"])
    sent = cached = 0
    for job, mode, path, signature, payload in _requests(work, plan, session):
        if path.is_file():
            _read_vote(path, signature)
            cached += 1
            continue
        if args.max_requests is not None and sent >= args.max_requests:
            print("Paused after {} new votes. Repeat label to resume.".format(sent))
            return
        print("Vote {}/{} · {} · {}".format(sent + cached + 1, total, job["id"][:12], mode), flush=True)
        vote = _check_vote(request_vote(args.endpoint, api_key, payload,
                                        retries=0 if args.max_requests is not None else 2))
        # A completed job survives interruptions. Partial files are never consumed.
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"signature": signature, "vote": vote}, f, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)
        print("Choice:", vote["choice"], flush=True)
        sent += 1
    print("Complete. {} new votes, {} reused.".format(sent, cached))


def decide(job, votes):
    """Only the explicit comparison is usable. A vote is not a global class."""
    primary = votes["motion"]["choice"]
    result = primary
    if primary in ("A", "B"):
        opposite = "B" if primary == "A" else "A"
        if "reverse" in votes and votes["reverse"]["choice"] != opposite:
            result = "order_disagreement"
        elif job[primary.lower()] != job["picked"]:
            result = "pick_conflict"
        else:
            result = "accepted"
    decision = {"job_id": job["id"], "window_id": job["window_id"], "split": job["split"],
                "task": job["task"], "stage": job["stage"], "a": job["a"], "b": job["b"],
                "picked": job["picked"], "v2_status": job["v2_status"], "votes": votes, "result": result}
    if "reference" in job:
        decision["reference"] = job["reference"]
    if "inventory" in job:
        decision["inventory"] = job["inventory"]
    return decision


def _decisions(work, plan, session):
    if digest(plan) != session["plan_hash"]:
        raise ValueError("Plan changed after labeling")
    votes = defaultdict(dict)
    for job, mode, path, signature, _ in _requests(work, plan, session):
        if not path.is_file():
            raise ValueError("Missing {} vote for {}. Run label again to resume.".format(mode, job["id"]))
        votes[job["id"]][mode] = _read_vote(path, signature)
    return [decide(j, votes[j["id"]]) for j in plan["jobs"]]


def _annotate(windows, episodes, decisions, plan, catalogs):
    by_id = {w["window_id"]: w for w in windows}
    approved = defaultdict(list)
    reasons = defaultdict(set)
    for j, d in zip(plan["jobs"], decisions):
        w = by_id[j["window_id"]]
        catalog = catalogs[w["scene_variant_id"]]
        if (j["picked"] != w["trajectory_picked_object_id"]
                or j["picked"] not in (j["a"], j["b"]) or j["a"] == j["b"]
                or j["split"] != w["split"] or j["variant"] != w["scene_variant_id"]
                or any(catalog[j[key]] != j["prompt_" + key] for key in ("a", "b"))):
            raise ValueError("Job disagrees with original preference index")
        reasons[w["window_id"]].add(d["result"])
        w["vlm_stage"] = j["stage"]
        if d["result"] == "accepted":
            approved[w["window_id"]].append(j["a"] if j["b"] == j["picked"] else j["b"])

    # Retain the entire candidate universe for auditing, never carry V2
    # supervision over to an unjudged, tied or rejected comparison.
    selected = []
    counts = Counter()
    for w in windows:
        wid = w["window_id"]
        w.pop("paired", None)
        w["v2_status"] = w["label_status"]
        w["v2_reason"] = w.get("abstain_reason")
        w.pop("evidence", None)
        w.update(label_source=VERSION, label_status="abstained", selected_for_training=False,
                 window_target_object=None, phase="unknown", label_confidence="unverified",
                 label_weight=0.0, abstain_reason="vlm_" + ("+".join(sorted(reasons[wid])) or "not_requested"))
        if approved[wid]:
            w.update(label_status="auto_labeled", selected_for_training=True,
                     window_target_object=w["trajectory_picked_object_id"], phase="directed_motion",
                     label_confidence="vlm_pick_agreement", label_weight=1.0, abstain_reason=None,
                     vlm_opponents=sorted(approved[wid]))
            selected.append(w)
            counts[w["source_id"], w["trajectory_id"]] += 1
    for episode in episodes:
        count = counts[episode["source_id"], episode["trajectory_id"]]
        episode.update(auto_labeled_windows=count, selected_windows=count)
    return selected


def _summary(decisions):
    by_task = defaultdict(Counter)
    for d in decisions:
        c = by_task[d["task"] + " / " + d["split"]]
        c["comparisons"] += 1
        c[d["result"]] += 1
        c["v2_" + d["v2_status"]] += 1
        if d["result"] == "accepted":
            c["accepted_from_" + d["v2_status"]] += 1
            c["accepted_for_" + d["picked"]] += 1
        for mode, vote in d["votes"].items():
            choice = vote["choice"]
            c[mode + "_choice_" + choice] += 1
            if choice in ("A", "B"):
                key = choice.lower()
                if mode == "reverse":
                    key = "a" if key == "b" else "b"
                c[mode + "_agrees_with_pick"] += int(d[key] == d["picked"])
    return dict(by_task)


def build(args):
    work, out = args.work_dir.resolve(), args.output_dir.resolve()
    if out.exists():
        raise FileExistsError("Use a new preference directory: {}".format(out))
    plan = _plan(work)
    folder = (args.preferences_dir or work / plan["source"]).resolve()
    manifest, episodes, windows, fp = original(folder)
    if fp != plan["source_fingerprint"]:
        raise ValueError("Original V2 index changed or mismatched")
    session = _read(work / "session.json")
    decisions = _decisions(work, plan, session)
    config = manifest["config"]
    selected = _annotate(windows, episodes, decisions, plan, manifest["catalogs"])
    matches, pairs, pair_report = build_pairs(
        selected, manifest["catalogs"], min_train_trajectories=config["min_train_trajectories"],
        max_cross_negatives=args.max_cross_negatives, seed=plan["seed"], vlm=True)
    report = {
        "label_mode": VERSION, "episodes": len(episodes), "candidate_windows": len(windows),
        "mark_candidates": plan.get("mark_candidates", False),
        "scene_inventory": plan.get("scene_inventory", False),
        "skipped_references": len(plan.get("skipped_references", [])),
        "eligible_episodes": sum(e["eligible"] for e in episodes),
        "auto_labeled_windows": len(selected), "selected_windows": len(selected),
        "paired_windows": len({m["window_id"] for m in matches}),
        "comparisons": len(decisions), "decisions": Counter(d["result"] for d in decisions),
        "by_task_split": _summary(decisions), "pairing": pair_report,
        "warnings": list(pair_report["warnings"]),
    }
    if any(not pair_report["split_counts"][s]["pairs"] for s in ("train", "validation")):
        report["warnings"].append("Training needs both train and validation pairs. This index is audit-only.")
    for source in manifest["sources"]:
        source["path"] = relative((folder / source["path"]).resolve(), out)
    paths = [s["path"] for s in manifest["sources"]]
    config.pop("directional", None)
    config.update(label_mode=VERSION, max_cross_negatives=args.max_cross_negatives,
                  hdf5_path=paths[0], additional_hdf5_paths=paths[1:], max_windows_per_trajectory_phase=0)
    manifest.pop("approach", None)
    manifest.update(label_version=VERSION, active_objects=pair_report["active_objects"],
                    pair_types=["instruction_swap"] + (["cross_trajectory"] if args.max_cross_negatives else []),
                    label_semantics="Pick-compatible VLM preferences only for explicitly compared instructions.",
                    vlm=dict(session, source_fingerprint=fp, modes=plan["modes"], splits=plan["splits"],
                             mark_candidates=report["mark_candidates"], scene_inventory=report["scene_inventory"],
                             sampling_seed=plan["seed"], limit_per_task=plan["limit_per_task"],
                             media=plan["media"], decisions_hash=digest(decisions), audit="vlm_votes.jsonl"))
    # Publish the validated index together. Do not mutate the V2 directory.
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp) / "index"
        temp.mkdir()
        for name, rows in (("episodes", episodes), ("windows", windows), ("matches", matches),
                           ("pairs", pairs), ("vlm_votes", decisions)):
            with (temp / (name + ".jsonl")).open("x", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(temp / "report.json", report)
        write_json(temp / "manifest.json", manifest)
        PreferenceDataset(temp)
        temp.rename(out)
    print("Output:", out)
    print("Review:", write_review(work, plan, decisions))
    print("Decisions:", dict(report["decisions"]))
    for split, stats in pair_report["split_counts"].items():
        print("{}: {} swaps, {} cross".format(split, stats["instruction_swap_pairs"], stats["cross_trajectory_pairs"]))
    if not all(pair_report["split_counts"][s]["pairs"] for s in ("train", "validation")):
        print("Audit only. Training requires both train and validation pairs.")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="Offline. Sample V2 windows and preview both cameras.")
    p.add_argument("--preferences-dir", type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--review-html", type=Path, help="Optional V2 review page in place of raw HDF5 for labeling")
    source.add_argument("--mark-candidates", action="store_true",
                        help="Add a numbered main-view reference at frame 0 using the original HDF5 camera and poses")
    p.add_argument("--tasks", type=int, nargs="+", help="One-based CF task numbers, e.g. 3 10 for Spatial 03/10")
    p.add_argument("--splits", nargs="+", choices=("train", "validation", "test"), default=["train"])
    p.add_argument("--limit-per-task", type=int, default=25, help="Pilot window cap per task, 0 for all")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--reverse-check", action="store_true", help="Require agreement under a second A/B order")
    p.add_argument("--start-control", action="store_true", help="Also query the start frame; diagnostic only")
    p.set_defaults(func=plan_requests)
    p = sub.add_parser("label", help="Send planned images and instruction pairs to a vision chat endpoint")
    p.add_argument("--endpoint", default=os.getenv("VLM_ENDPOINT"))
    p.add_argument("--model", default=os.getenv("VLM_MODEL"))
    p.add_argument("--max-requests", type=int, help="Cap new requests this invocation and disable automatic retries")
    p.set_defaults(func=label)
    p = sub.add_parser("build", help="Offline. Convert completed votes into Scorer indices.")
    p.add_argument("--preferences-dir", type=Path, help="Override location if V2 files have moved")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-cross-negatives", type=int, default=0, help="Optional reciprocal, stage-matched pairs")
    p.set_defaults(func=build)
    for stage in sub.choices.values():
        stage.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
