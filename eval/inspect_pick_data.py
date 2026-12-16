"""Read-only inspection of collect_pick_data.py HDF5 files; no model/simulator.

python eval/inspect_pick_data.py --args.hdf5_path datasets/picks.hdf5
python eval/inspect_pick_data.py --args.hdf5_path datasets/picks.hdf5 --args.demo demo_0 --args.preview
python eval/inspect_pick_data.py --args.hdf5_path datasets/picks.hdf5 --args.export_videos
"""

from collections import Counter
import dataclasses
from pathlib import Path
import re
from typing import Optional

import h5py
import numpy as np


@dataclasses.dataclass
class Args:
    hdf5_path: Path

    # Select demo_0, demo_1, ...; omit for an overview or batch video export.
    demo: Optional[str] = None

    # Observation index; negative indices count from the available committed end.
    frame: int = -1

    # Maximum number of outgoing executed actions to print from this frame.
    window_length: int = 5

    # Export a main/wrist contact sheet as a PNG, without requiring a GUI.
    preview: bool = False

    # Uniform samples including first/last; selected frame is also included.
    # Set to 1 to export only the selected frame.
    preview_frames: int = 6

    # Defaults to <hdf5_stem>_preview/ for PNGs and <hdf5_stem>_videos/ for MP4s.
    output_dir: Optional[Path] = None

    # Limit overview table rows; 0 prints every trajectory.
    list_limit: int = 50

    # Export missing main-camera MP4s for complete episodes, optionally only --args.demo.
    export_videos: bool = False


def _plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _short(value, limit=200):
    text = str(_plain(value)).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + " ... [truncated; {} chars]".format(len(text))


def _natural_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _dataset(group, name):
    value = group.get(name)
    return value if isinstance(value, h5py.Dataset) else None


def _image_dataset(group, camera):
    paths = ("image", "obs/agentview_rgb") if camera == "main" else ("wrist_image", "obs/eye_in_hand_rgb")
    for path in paths:
        result = _dataset(group, path)
        if result is not None:
            return result
    return None


def _length(dataset):
    return dataset.shape[0] if dataset is not None and dataset.ndim else 0


def _counts(group):
    # Missing commit markers are not permission to treat stored rows as valid.
    return (max(0, int(group.attrs.get("num_samples", 0))),
            max(0, int(group.attrs.get("num_observations", 0))))


def _available_observations(group):
    _, declared = _counts(group)
    streams = [_dataset(group, "state"), _image_dataset(group, "main"), _image_dataset(group, "wrist")]
    lengths = [_length(ds) for ds in streams if ds is not None]
    return min([declared] + lengths) if lengths else 0


def _alignment_issues(group):
    actions, observations = _counts(group)
    issues = []
    for marker in ("num_samples", "num_observations"):
        if marker not in group.attrs:
            issues.append("missing {} commit marker".format(marker))
    if observations != actions + 1 and (actions or observations):
        issues.append("expected T+1 observations, got {} actions / {} observations".format(actions, observations))
    for name, count in (("actions", actions), ("image", observations),
                        ("wrist_image", observations), ("state", observations)):
        ds = _dataset(group, name)
        if ds is None:
            if count:
                issues.append("missing {}".format(name))
        elif _length(ds) != count:
            issues.append("{}: committed={}, stored={}".format(name, count, _length(ds)))
    if group.attrs.get("status") == "collecting":
        issues.append("unfinished episode; inspect only, exclude from training")
    return issues


def _print_overview(handle, names, limit):
    print("File: {}".format(Path(handle.filename).resolve()))
    for key in ("schema_version", "detector_version", "collection_stop_mode", "created_at_utc",
                "run_status", "suite", "model_name", "input_modality"):
        print("  {}: {}".format(key, _short(handle.attrs.get(key, "unknown"))))
    groups = [handle["data"][name] for name in names]
    valid = [group for group in groups if bool(group.attrs.get("pick_valid", False))
             and group.attrs.get("status") == "complete"]
    following = sum(group.attrs.get("pick_matches_prompt", -1) == 1 for group in valid)
    wrong = sum(group.attrs.get("pick_matches_prompt", -1) == 0 for group in valid)
    print("Trajectories: {}; valid picks: {}; match: {}; wrong object: {}; unknown pick/match: {}".format(
        len(groups), len(valid), following, wrong, len(groups) - following - wrong))
    reasons = Counter(str(group.attrs.get("end_reason", "unknown")) for group in groups)
    objects = Counter(str(group.attrs.get("actual_picked_object_id") or "unknown") for group in valid)
    triggers = Counter(str(group.attrs.get("pick_trigger") or "unrecorded") for group in valid)
    print("End reasons (from episodes): {}".format(dict(sorted(reasons.items()))))
    print("Picked objects (valid picks): {}".format(dict(sorted(objects.items()))))
    print("Pick triggers (valid picks; older files may be unrecorded): {}".format(dict(sorted(triggers.items()))))
    print("\ndemo | task | init | repeat | actions(committed/stored) | observations(committed/stored) | end | picked | match")
    shown = names[:limit] if limit else names
    for name in shown:
        group = handle["data"][name]
        actions, observations = _counts(group)
        match = {1: "yes", 0: "no", -1: "unknown"}.get(group.attrs.get("pick_matches_prompt", -1), "unknown")
        print("{} | {} | {} | {} | {}/{} | {}/{} | {} | {} | {}".format(
            name, group.attrs.get("task_id", "?"), group.attrs.get("init_state_id", "?"),
            group.attrs.get("repeat_id", "?"), actions, _length(_dataset(group, "actions")),
            observations, _length(_image_dataset(group, "main")), group.attrs.get("end_reason", "unknown"),
            group.attrs.get("actual_picked_object_id") or "unknown", match))
        for issue in _alignment_issues(group):
            print("  WARNING: {}".format(issue))
    if len(shown) < len(names):
        print("... {} more trajectories; use --args.list_limit 0 to list all.".format(len(names) - len(shown)))


def _print_fields(group, prefix="", seen=None):
    seen = {} if seen is None else seen
    preferred = {"image": 0, "wrist_image": 1, "state": 2, "actions": 3} if not prefix else {}
    for name in sorted(group.keys(), key=lambda key: (preferred.get(key, 4), _natural_key(key))):
        value = group[name]
        path = prefix + name
        # HDF5 visititems omits hard-link aliases; explicitly show their targets.
        address = h5py.h5o.get_info(value.id).addr
        if address in seen:
            print("  {} -> {} [hard link]".format(path, seen[address]))
            continue
        seen[address] = path
        if isinstance(value, h5py.Group):
            _print_fields(value, path + "/", seen)
        else:
            suffix = ""
            if path.startswith("policy_queries/") and name == "actions":
                suffix = " [proposal; executed_steps={}]".format(value.parent.attrs.get("executed_steps", "?"))
            print("  {}: shape={}, dtype={}{}".format(path, value.shape, value.dtype, suffix))


def _resolve_frame(frame, count):
    index = frame + count if frame < 0 else frame
    if index < 0 or index >= count:
        raise ValueError("Observation frame {} is outside {} available committed observations".format(frame, count))
    return index


def _print_frame(group, index, window_length):
    print("\nObservation [{}]".format(index))
    for name in ("sim_time", "state", "obs/ee_pos", "obs/gripper_states"):
        ds = _dataset(group, name)
        if ds is not None and index < _length(ds):
            print("  {}[{}] = {}".format(name, index, np.array2string(np.asarray(ds[index]), precision=5)))
    actions = _dataset(group, "actions")
    n_actions = min(_counts(group)[0], _length(actions))
    if 0 < index <= n_actions:
        print("  Incoming actions[{}] (led to this observation): {}".format(
            index - 1, np.array2string(actions[index - 1], precision=5)))
    if index < n_actions:
        end = min(index + window_length, n_actions)
        print("  Outgoing executed actions[{}:{}] (start at this observation):\n{}".format(
            index, end, np.array2string(actions[index:end], precision=5)))
        for key in ("policy_query_id", "policy_query_step"):
            ds = _dataset(group, key)
            if ds is not None and index < _length(ds):
                print("  {}[{}] = {}".format(key, index, ds[index]))
    else:
        print("  No outgoing executed action at this observation (normal for the terminal frame).")
    scalar_evidence = ("co_motion_eef_rise", "co_motion_window_ready",
                       "gripper_command_valid", "gripper_close_command")
    scalar_values = {}
    for key in scalar_evidence:
        ds = _dataset(group, "label_evidence/" + key)
        if ds is not None and ds.ndim == 1 and index < ds.shape[0]:
            scalar_values[key] = ds[index]
    if scalar_values:
        print("  Co-motion window/command evidence:")
        for key in scalar_evidence:
            print("    {}={}".format(key, _short(scalar_values[key]) if key in scalar_values else "unavailable"))
        print("    gripper_close_command means a positive incoming command, not measured physical closure.")
        if not scalar_values.get("co_motion_window_ready", False):
            print("    Window is not ready; partial/initial drift and rise values do not confirm co-motion.")
    else:
        print("  Co-motion window/command evidence unavailable (older file or incomplete recording).")
    names = _dataset(group, "object_names")
    if names is not None:
        print("  Pick evidence by object (oracle labels, not model inputs):")
        for column, name in enumerate(names.asstr()[:]):
            values = []
            for key in ("grasp_contact", "lift_height", "eef_distance", "stable_count", "contact_valid",
                        "co_motion_candidate_count", "co_motion_valid", "co_motion_relative_drift",
                        "co_motion_object_rise"):
                ds = _dataset(group, "label_evidence/" + key)
                if ds is not None and ds.ndim == 2 and index < ds.shape[0] and column < ds.shape[1]:
                    values.append("{}={}".format(key, _short(ds[index, column])))
            print("    {}: {}".format(name, ", ".join(values) or "unavailable"))
        print("    stable_count is the contact-branch count; co_motion_candidate_count does not itself confirm a pick.")


def _preview_indices(count, requested, selected):
    if count == 0:
        return []
    if requested == 1:
        return [selected]
    return sorted(set(np.linspace(0, count - 1, min(requested, count), dtype=int).tolist()) | {selected})


def _save_preview(group, path, indices):
    from PIL import Image, ImageDraw, ImageOps

    cell, gap, header, label = 224, 12, 64, 24
    sheet = Image.new("RGB", (cell * 2 + gap * 3, header + len(indices) * (cell + label + gap)), "#edf1f5")
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 8), "{} | end={} | picked={}".format(group.name,
              group.attrs.get("end_reason", "unknown"), group.attrs.get("actual_picked_object_id") or "unknown"), fill="black")
    draw.text((gap, 32), "Main camera", fill="black")
    draw.text((cell + gap * 2, 32), "Wrist camera", fill="black")
    for row, frame in enumerate(indices):
        y = header + row * (cell + label + gap)
        for column, camera in enumerate(("main", "wrist")):
            x = gap + column * (cell + gap)
            draw.text((x, y), "observation {}".format(frame), fill="black")
            ds = _image_dataset(group, camera)
            if ds is None or frame >= _length(ds):
                draw.text((x, y + label + 16), "Camera unavailable", fill="red")
                continue
            pixels = np.asarray(ds[frame])
            if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
                raise ValueError("{} must contain uint8 HWC RGB frames".format(ds.name))
            tile = ImageOps.contain(Image.fromarray(pixels), (cell, cell))
            sheet.paste(tile, (x + (cell - tile.width) // 2, y + label + (cell - tile.height) // 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    print("\nPreview: {} (observations {})".format(path.resolve(), indices))


def _export_videos(data, names, video_dir):
    if __package__:
        from .collect_pick_data import _save_episode_video
    else:
        from collect_pick_data import _save_episode_video

    saved = existing = skipped = 0
    failed = []
    for name in names:
        group = data[name]
        if _plain(group.attrs.get("status")) != "complete":
            skipped += 1
            continue
        target = video_dir / (name + ".mp4")
        if target.is_file() and target.stat().st_size > 0:
            existing += 1
        elif _save_episode_video(group, video_dir):
            saved += 1
        else:
            failed.append(name)
    print("Videos: saved={}, existing={}, incomplete={}, failed={} in {}".format(
        saved, existing, skipped, len(failed), video_dir.resolve()))
    if failed:
        raise RuntimeError("MP4 export failed for: {}".format(", ".join(failed)))


def inspect_pick_data(args: Args) -> None:
    if args.window_length < 1 or args.preview_frames < 1 or args.list_limit < 0:
        raise ValueError("window_length/preview_frames must be positive and list_limit nonnegative")
    if args.preview and args.demo is None:
        raise ValueError("Use --args.demo demo_0 with --args.preview to select a trajectory")
    path = Path(args.hdf5_path)
    # Never request write access, including when exporting a preview.
    with h5py.File(path, "r") as handle:
        if not isinstance(handle.get("data"), h5py.Group):
            raise ValueError("Expected a /data group from collect_pick_data.py")
        names = sorted((name for name in handle["data"] if isinstance(handle["data"][name], h5py.Group)), key=_natural_key)
        _print_overview(handle, names, args.list_limit)
        if args.demo is not None and args.demo not in names:
            raise ValueError("Unknown trajectory {!r}; choose a demo name from the overview".format(args.demo))
        if args.export_videos:
            video_dir = Path(args.output_dir) if args.output_dir is not None else path.with_name(path.stem + "_videos")
            _export_videos(handle["data"], [args.demo] if args.demo is not None else names, video_dir)
        if args.demo is None:
            return
        group = handle["data"][args.demo]
        print("\n{} attributes (long values truncated):".format(group.name))
        for key in sorted(group.attrs):
            print("  {}: {}".format(key, _short(group.attrs[key])))
        print("\nDataset fields:")
        _print_fields(group)
        print("  state=8D proprio; robot_states=9D; states=MuJoCo state; proposal chunks may include unexecuted actions.")
        count = _available_observations(group)
        print("\nAvailable committed observations: {} / {}".format(count, _counts(group)[1]))
        if not count:
            print("No committed observation is available; skipping frame inspection and preview.")
            return
        index = _resolve_frame(args.frame, count)
        _print_frame(group, index, args.window_length)
        if args.preview:
            images_available = any(_image_dataset(group, camera) is not None for camera in ("main", "wrist"))
            if not images_available:
                print("No camera datasets available; skipping preview.")
                return
            output_dir = Path(args.output_dir) if args.output_dir is not None else path.with_name(path.stem + "_preview")
            preview_path = output_dir / (args.demo + "_overview.png")
            if preview_path.resolve() == path.resolve() or (preview_path.exists() and preview_path.samefile(path)):
                raise ValueError("Preview output must not overwrite the input HDF5 file")
            _save_preview(group, preview_path, _preview_indices(count, args.preview_frames, index))


if __name__ == "__main__":
    import tyro

    tyro.cli(inspect_pick_data)
