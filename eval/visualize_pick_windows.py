"""Build a portable, offline pick-window review page (Python 3.8+).

python eval/visualize_pick_windows.py --preferences-dir datasets/libero_cf_pick/preferences
Only the preference indices and their original HDF5 files are needed at build time.
"""

import argparse
import base64
from collections import Counter, defaultdict
import io
import json
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .pick_action_windows import _query_window, _validate_episode
    from .pick_instruction_catalog import candidate_ids
    from .pick_preference_dataset import PreferenceDataset
    from .pick_window_labels import DIRECTIONAL_V1, DIRECTIONAL_VERSION
else:
    from pick_action_windows import _query_window, _validate_episode
    from pick_instruction_catalog import candidate_ids
    from pick_preference_dataset import PreferenceDataset
    from pick_window_labels import DIRECTIONAL_V1, DIRECTIONAL_VERSION


# Previously generated reports may refer to the strict directional v1 indices.
_DIRECTIONAL_VERSIONS = (DIRECTIONAL_V1, DIRECTIONAL_VERSION)


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _json(value):
    # Texts in the HDF5 may contain arbitrary markup, including a closing script tag.
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def _summarize(rows):
    labeled = [w for w in rows if w["label"] is not None]
    thirds = Counter(w["third"] for w in labeled)
    distances = Counter(w["distance_bin"] for w in labeled)
    candidates = Counter(w["third"] for w in rows)
    return {
        "candidates": len(rows), "labeled": len(labeled),
        "strengths": dict(Counter(w["strength"] for w in labeled)),
        "before_last_attempt_labeled": sum(w["before_last"] for w in labeled),
        "selected": sum(w["selected"] for w in rows),
        "paired": sum(w["paired"] for w in rows),
        "thirds": [thirds[k] for k in range(3)],
        "candidate_thirds": [candidates[k] for k in range(3)],
        "first_query_labeled": sum(w["start"] == 0 for w in labeled),
        "first_query_candidates": sum(w["start"] == 0 for w in rows),
        "distances": [distances[k] for k in range(3)],
        "trajectories": len({w["episode"] for w in rows}),
        "labeled_trajectories": len({w["episode"] for w in labeled}),
        "by_object": {obj: [sum(w["target"] == obj and w["third"] == k for w in labeled)
                            for k in range(3)] for obj in sorted({w["target"] for w in rows})},
    }


def _geometry(path, positions, names, target):
    """Independent of label logic. All geometry here is relative to the initial EEF, in mm."""
    vectors = 1000. * (positions - path[0])
    trace = 1000. * (path - path[0])
    delta = trace[-1]
    travel = np.linalg.norm(delta)
    distances = np.linalg.norm(vectors, axis=1)
    progress = distances - np.linalg.norm(vectors - delta, axis=1)
    cos = [float(np.clip(np.dot(v, delta) / (d * travel), -1, 1))
           if travel > 1e-6 and d > 1e-6 else None for v, d in zip(vectors, distances)]
    objects = [{"name": name, "pos": v.round(4).tolist(), "distance": float(d),
                "cos": c, "gain": float(p)}
               for name, v, d, c, p in zip(names, vectors, distances, cos, progress)]
    i = names.index(target)
    others = [j for j in range(len(names)) if j != i]
    projected = None if None in cos else float(travel * (cos[i] - max(cos[j] for j in others)))
    relative = float(progress[i] - max(progress[j] for j in others))
    return trace.round(4).tolist(), objects, [float(progress[i]), projected, relative]


def _read_episode(group, records, episode_index):
    n = _validate_episode(group)
    target = _text(group.attrs["actual_picked_object_id"])
    first = int(group.attrs.get("first_pick_observation_index", group.attrs.get("pick_end_observation_index", -1)))
    if not 0 < first <= n:
        raise ValueError("{}: invalid first pick observation {}".format(group.name, first))
    all_names = [_text(k) for k in group["object_names"][:]]
    names = list(candidate_ids(group))
    # A gripped non-candidate is normally rejected. Keep it visible to explain the rejection.
    if target not in names:
        names.append(target)
    indices = [all_names.index(name) for name in names]
    xyz = group["obs/ee_pos"][:n + 1].astype(float)
    centers = group["label_evidence/object_positions"][:n + 1].astype(float)
    # These diagnostic bins use actual commands, independent of filtering decisions.
    # A command at action t is first reflected in observation t+1.
    closed = np.r_[False, group["actions"][:first, 6] > 0]
    close_steps = np.flatnonzero(closed)
    first_close = int(close_steps[0]) if close_steps.size else None
    reopens = np.flatnonzero(closed[:-1] & ~closed[1:]) + 1
    last_reopen = int(reopens[-1]) if reopens.size else 0
    contact = group["label_evidence/grasp_contact"][:n + 1].astype(bool)
    if (xyz.shape != (n + 1, 3) or centers.shape != (n + 1, len(all_names), 3)
            or not np.isfinite(xyz).all() or not np.isfinite(centers).all()):
        raise ValueError("{}: invalid positions".format(group.name))
    for row in sorted(records, key=lambda r: r["window_start"]):
        length = row["window_length"]
        start, _ = _query_window(group, row["policy_query_id"], length, n)
        end = start + length
        if (start != row["window_start"] or first != row["first_pick_observation_index"]
                or target != row["trajectory_picked_object_id"]
                or any(_text(group.attrs[k]) != row[k] for k in ("scene_id", "split_group_id"))):
            raise ValueError("{}: source and window disagree".format(row["window_id"]))
        trace, objects, metrics = _geometry(xyz[start:end + 1], centers[start, indices], names, target)
        dist = objects[names.index(target)]["distance"]
        # Legacy progress allowed moving objects. Only compare like-for-like measurements.
        directional = row.get("label_source") in _DIRECTIONAL_VERSIONS
        evidence = row.get("evidence", {}) if directional else {}
        mismatch = any(k in evidence and (v is None or not np.isclose(evidence[k] * 1000, v, atol=.001))
                       for k, v in zip(("target_progress", "projected_margin_m", "relative_progress_m"), metrics))
        label = row["window_target_object"] if row["label_status"] == "auto_labeled" else None
        strength = None
        if label:
            strength = "legacy"
            if directional:
                strength = "weak" if row.get("label_confidence") == "approach_trend" else "strong"
        approach = evidence.get("approach", {})
        future_steps = approach.get("future_steps", 0)
        if not isinstance(future_steps, int) or not 0 <= future_steps <= n - end:
            raise ValueError("{}: invalid future horizon".format(row["window_id"]))
        future_path = []
        if future_steps and ("future_progress_m" in approach or "step_group_progress_m" in approach):
            after = end + future_steps
            future_path = ((xyz[end:after + 1] - xyz[start]) * 1000).round(4).tolist()
            # Labeling uses the same frozen centers for the current and subsequent segments.
            _, _, future_metrics = _geometry(xyz[end:after + 1], centers[start, indices], names, target)
            future_keys = ("future_progress_m", "future_projected_margin_m", "future_relative_progress_m")
            mismatch |= any(k in approach and (v is None or not np.isclose(approach[k] * 1000, v, atol=.001))
                            for k, v in zip(future_keys, future_metrics))
        before_close = first_close is not None and end < first_close and not contact[start:end + 1].any()
        yield {
            "id": row["window_id"], "episode": episode_index, "source": row["source_id"],
            "demo": row["trajectory_id"], "query": row["policy_query_id"], "split": row["split"],
            "start": start, "end": end, "first": first, "target": target,
            "third": min(2, 3 * start // first), "distance_mm": dist,
            "distance_bin": 0 if dist <= 100 else 1 if dist <= 200 else 2,
            "label": label, "strength": strength, "weight": row.get("label_weight"),
            "first_close": first_close, "before_last": row.get("earlier_attempt", start < last_reopen),
            "retry_close": row.get("retry_close"), "retry_target": row.get("retry_target"),
            "close_bin": min(4, (first_close - start - 1) // 10) if before_close else None,
            "approach": approach, "future_path": future_path, "shared_with": evidence.get("shared_with"),
            "selected": bool(row.get("selected_for_training")), "paired": row["paired"],
            "reason": row.get("abstain_reason", ""), "attempt": row.get("attempt_start"),
            "objects": objects, "path": trace, "metrics": metrics, "mismatch": mismatch,
        }


def _read_index(folder):
    dataset = PreferenceDataset(folder)
    files = {r["source_id"]: Path(r["path"]) for r in dataset.validate_sources(check_hash=True)}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in dataset.iter_review_windows():
        grouped[row["source_id"]][row["trajectory_id"]].append(row)

    episodes, rows = [], []
    for source, demos in grouped.items():
        with h5py.File(files[source], "r") as f:
            for demo in sorted(demos, key=lambda name: int(name.rsplit("_", 1)[-1])):
                g = f["data/" + demo]
                rows.extend(_read_episode(g, demos[demo], len(episodes)))
                episodes.append({
                    "source": source, "file": files[source].name, "demo": demo,
                    "task": _text(g.attrs.get("task_key", g.attrs["scene_id"])),
                    "init": int(g.attrs["init_state_id"]), "repeat": int(g.attrs["repeat_id"]),
                    "prompt": _text(g.attrs["collection_prompt"]),
                    "requested": _text(g.attrs.get("requested_object_id", "")),
                })
    if not rows:
        raise ValueError("No candidate windows in {}. Check report.json.".format(folder))
    m = dataset.manifest
    margin = None
    if m.get("label_version") in _DIRECTIONAL_VERSIONS:
        margin = 1000 * m["config"]["directional"]["margin_m"]
    return {"name": folder.name, "version": m.get("label_version"), "margin": margin,
            "graded": m.get("label_version") == DIRECTIONAL_VERSION,
            "summary": _summarize(rows), "episodes": episodes, "windows": rows}, files


def _jpeg(frame):
    from PIL import Image

    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB HDF5 images")
    stream = io.BytesIO()
    Image.fromarray(frame).save(stream, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _write_media(fp, data, files):
    """Encode each shared boundary once. The page parses frames one episode at a time."""
    batches = defaultdict(dict)
    for w in data["windows"]:
        indices = batches[w["source"]].setdefault(w["episode"], set())
        indices.update((w["start"], w["end"]) if data["endpoints"] else range(w["start"], w["end"] + 1))
    for source, episodes in batches.items():
        with h5py.File(files[source], "r") as f:
            for i, steps in episodes.items():
                g = f["data/" + data["episodes"][i]["demo"]]
                cameras = [g["image"], g["wrist_image"]]
                fp.write('<script type="application/json" id="frames-{}">'.format(i))
                frames = {t: [_jpeg(camera[t]) for camera in cameras] for t in sorted(steps)}
                fp.write(_json(frames))
                fp.write("</script>\n")
                if (i + 1) % 25 == 0:
                    print("Encoded {} / {} trajectories".format(i + 1, len(data["episodes"])), flush=True)


def build_report(preferences_dir, output, *, endpoints_only=False):
    """Generate a standalone HTML file, or just return counts if output is None."""
    folder = Path(preferences_dir).resolve()
    if output is not None:
        output = Path(output)
        if output.suffix.lower() != ".html":
            raise ValueError("Choose an .html output filename")
        if output.exists():
            raise FileExistsError(output)
    data, files = _read_index(folder)
    if output is None:
        return data["summary"]
    data["endpoints"] = endpoints_only
    template = Path(__file__).with_name("pick_window_review.html").read_text(encoding="utf-8")
    before, after = template.split("<!--PICK_DATA-->")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as fp:
        try:
            fp.write(before)
            fp.write('<script id="pick-data" type="application/json">' + _json(data) + '</script>\n')
            _write_media(fp, data, files)
            fp.write(after)
        except BaseException:
            fp.close()
            output.unlink()
            raise
    return data["summary"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences-dir", "--args.preferences_dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="New HTML file. Defaults to <preferences-dir>_review.html alongside the folder.")
    parser.add_argument("--endpoints-only", action="store_true", help="Embed only the first and last frame for smaller files.")
    parser.add_argument("--summary-only", action="store_true", help="Print counts without encoding frames or writing HTML.")
    args = parser.parse_args(argv)
    folder = args.preferences_dir.resolve()
    output = None if args.summary_only else args.output or folder.with_name(folder.name + "_review.html")
    print("Verifying sources and reading annotations...", flush=True)
    summary = build_report(folder, output, endpoints_only=args.endpoints_only)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if output is not None:
        print("Open locally:", output.resolve())


if __name__ == "__main__":
    main()
