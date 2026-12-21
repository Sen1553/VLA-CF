"""Collect LIBERO-CF pick rollouts, optionally finishing the final query prefix.

Run from the repository root in the same environment as main_cf.py:
    python eval/collect_pick_data.py --args.task_ids 3 --args.num_init_states 10

See collect_pick_data.md for the schema and labeling conventions. Simulator and
policy dependencies are imported only by collect_pick_data(), so the detector,
writer and rollout loop can be tested without a renderer or a model server.
"""

from collections import deque
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Literal, Optional, Tuple
import uuid

import h5py
import numpy as np


SCHEMA_VERSION = "libero_cf_pick_v1"
DETECTOR_VERSION = "contact_or_co_motion_hold_v2"
DUMMY_ACTION = [0.0] * 6 + [-1.0]


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    task_suite_name: str = "libero_cf_object"

    # Zero-based: Object04 = 3, Object09 = 8. An empty tuple selects all tasks.
    task_ids: Tuple[int, ...] = (3,)

    # Explicit IDs override the contiguous start/count selection.
    init_state_ids: Tuple[int, ...] = ()

    init_state_start: int = 0
    num_init_states: int = 10
    repeats_per_init: int = 1
    seed: int = 7
    max_steps: int = 280
    num_steps_wait: int = 10
    resize_size: int = 224
    render_size: int = 256
    replan_steps: int = 5

    # After a unique pick, finish this query's planned prefix (usually 5 steps).
    # Environment termination, step limits and errors still stop immediately.
    finish_query_after_pick: bool = False

    lift_height: float = 0.03
    stable_steps: int = 5
    max_eef_distance: float = 0.20

    # Supplement contact-based detection with sustained object/EEF co-motion.
    enable_co_motion: bool = True

    # Consecutive post-action observations (5 samples span 4 time intervals).
    co_motion_steps: int = 5

    co_motion_max_eef_distance: float = 0.12
    co_motion_max_relative_drift: float = 0.005
    co_motion_min_rise: float = 0.01

    output_path: Optional[Path] = None

    # Save one main-camera MP4 per trajectory to <output_stem>_videos/.
    save_video: bool = False

    model_name: Optional[str] = None
    expected_modality: Optional[Literal["language", "vision", "vision_language"]] = None
    expected_policy_mode: Optional[Literal["normal", "cag_tf", "cag_va"]] = None

    # Override both together; never guess an object identity from arbitrary text.
    prompt_override: Optional[str] = None
    requested_object_id: Optional[str] = None

    stop_on_error: bool = False

    # Pause before each policy query, check Linux host health and stop on errors.
    low_load: bool = False


def _check_linux_host(proc=Path("/proc")):
    """Best-effort early stop while the kernel can still schedule the collector."""
    if not sys.platform.startswith("linux"):
        return
    # Linux TAINT_DIE (bit 7) indicates a kernel Oops/BUG. A proprietary
    # display driver can set other taint bits on a perfectly usable machine.
    taint = int((proc / "sys/kernel/tainted").read_text())
    if taint & (1 << 7):
        raise RuntimeError("Kernel Oops/BUG reported since boot (taint bit 7). Stopping collection.")
    memory = {}
    for line in (proc / "meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            memory[key] = int(value.split()[0])  # kB in /proc/meminfo
    reserve = min(8 * 1024**2, memory["MemTotal"] // 10)
    if memory["MemAvailable"] < reserve:
        raise RuntimeError("Low system memory: MemAvailable={} KiB, reserve={} KiB. Stopping collection."
                           .format(memory["MemAvailable"], reserve))


def _json(value):
    def default(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, Path):
            return str(item)
        raise TypeError("Cannot serialize {}".format(type(item).__name__))

    return json.dumps(value, ensure_ascii=False, default=default)


def _validate_args(args):
    for field in ("num_init_states", "repeats_per_init", "max_steps", "resize_size",
                  "render_size", "replan_steps", "stable_steps"):
        if getattr(args, field) < 1:
            raise ValueError("{} must be positive".format(field))
    if args.init_state_start < 0 or args.num_steps_wait < 0:
        raise ValueError("init_state_start and num_steps_wait must be nonnegative")
    if args.co_motion_steps < 2:
        raise ValueError("co_motion_steps must be at least 2")
    for field in ("lift_height", "max_eef_distance", "co_motion_max_eef_distance",
                  "co_motion_max_relative_drift", "co_motion_min_rise"):
        if not np.isfinite(getattr(args, field)) or getattr(args, field) <= 0:
            raise ValueError("{} must be finite and positive".format(field))
    if (args.prompt_override is None) != (args.requested_object_id is None):
        raise ValueError("prompt_override and requested_object_id must be supplied together")
    if args.prompt_override is not None:
        if not args.prompt_override.strip() or not args.requested_object_id.strip():
            raise ValueError("Prompt and requested object must not be empty")
        if len(args.task_ids) != 1:
            raise ValueError("A prompt override requires exactly one task_id")


def _select_ids(explicit, total, start=0, count=None):
    ids = list(explicit) if explicit else list(range(start, total if count is None else start + count))
    if not ids or len(set(ids)) != len(ids) or any(i < 0 or i >= total for i in ids):
        raise ValueError("IDs {} must be unique and within [0, {})".format(ids, total))
    return ids


def _resolve_prompt(task, spec, args):
    if args.prompt_override is not None:
        return args.prompt_override, args.requested_object_id
    # obj_of_interest and the original training goal can refer to another object.
    return task.language, spec["following_condition"].split()[1]


def _controller_config_json(robot):
    # robosuite 1.4.1 injects an actual MjSim instance into this dictionary.
    # Store the serializable configuration, not the live simulator reference.
    return _json({key: value for key, value in robot.controller_config.items() if key != "sim"})


def _save_episode_video(group, video_dir) -> bool:
    """Export committed main-camera frames without changing trajectory labels."""
    temporary_path = None
    try:
        n_frames = int(group.attrs.get("num_observations", 0))
        if n_frames <= 0 or "image" not in group:
            logging.info("Skipping video for %s: no recorded observations", group.name)
            return False
        import imageio.v2 as imageio

        video_dir = Path(video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        demo_name = group.name.rsplit("/", 1)[-1]
        video_path = video_dir / (demo_name + ".mp4")
        if video_path.exists():
            raise FileExistsError("Video already exists: {}".format(video_path))
        temporary_path = video_dir / (".{}-{}.partial.mp4".format(demo_name, uuid.uuid4().hex))
        # Use simulation time, independent of inference/encoding wall-clock time.
        fps = float(group.attrs["control_freq"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video requires a finite positive control_freq")
        frames = group["image"]
        if len(frames) < n_frames:
            raise ValueError("Missing committed main-camera frames for {}".format(group.name))
        with imageio.get_writer(str(temporary_path), format="FFMPEG", mode="I", fps=fps,
                                codec="libx264", macro_block_size=2, output_params=["-threads", "1"]) as video:
            for frame_id in range(n_frames):
                # Images already have the correct orientation. Stream from disk
                # so video export does not duplicate the whole episode in RAM.
                video.append_data(frames[frame_id])
        if not temporary_path.stat().st_size:
            raise RuntimeError("Encoder produced an empty MP4")
        temporary_path.replace(video_path)
        temporary_path = None
        logging.info("Saved main-camera video: %s (%d frames)", video_path, n_frames)
        return True
    except Exception:
        # Video is for inspection; encoding problems must not discard training
        # data, change pick outcomes, or mask an existing rollout exception.
        logging.exception("Failed to export main-camera video for %s", group.name)
        return False
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logging.warning("Could not remove partial video: %s", temporary_path, exc_info=True)


def _rotation_from_xyzw(quaternion):
    """Return the EEF-to-world rotation; do not mutate the observation buffer."""
    quat = np.asarray(quaternion, dtype=np.float64)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("EEF quaternion must be a finite xyzw vector")
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("EEF quaternion must have finite nonzero norm")
    x, y, z, w = quat / norm
    return np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


class StablePickDetector:
    """Latch the first contact-based OR kinematically confirmed pick event.

    Both branches use per-object initial height. Co-motion additionally requires
    sustained closing commands, lift/proximity, EEF-local position stability and
    upward object/EEF displacement. These are configurable labeling heuristics,
    not proof of support clearance or future grasp stability.
    """

    def __init__(self, initial_positions, args):
        self.initial_z = np.asarray(initial_positions, dtype=np.float64)[:, 2].copy()
        self.args = args
        self.counts = np.zeros(len(self.initial_z), dtype=np.int32)
        self.co_motion_counts = np.zeros_like(self.counts)
        self.co_motion_valid = np.zeros(len(self.counts), dtype=bool)
        self.co_motion_relative_drift = np.zeros(len(self.counts))
        self.co_motion_object_rise = np.zeros(len(self.counts))
        self.co_motion_eef_rise = 0.0
        self.co_motion_window_ready = False
        self.gripper_command_valid = False
        self.gripper_close_command = False
        self._history = deque(maxlen=args.co_motion_steps)
        self._event = None
        self.trigger = ""

    def update(self, positions, grasped, eef_pos, *, eef_quat=None, gripper_command=None):
        positions = np.asarray(positions, dtype=np.float64)
        eef_pos = np.asarray(eef_pos, dtype=np.float64)
        if positions.shape != (len(self.initial_z), 3) or eef_pos.shape != (3,):
            raise ValueError("Object/EEF positions have unexpected shapes")
        if not np.isfinite(positions).all() or not np.isfinite(eef_pos).all():
            raise ValueError("Object/EEF positions must be finite")
        grasped = np.asarray(grasped, dtype=bool)
        if grasped.shape != self.counts.shape:
            raise ValueError("One grasp-contact flag is required per object")
        lift = positions[:, 2] - self.initial_z
        distance = np.linalg.norm(positions - eef_pos, axis=1)
        eligible = (grasped
                    & (lift >= self.args.lift_height)
                    & (distance <= self.args.max_eef_distance))
        self.counts = np.where(eligible, self.counts + 1, 0).astype(np.int32)
        contact_valid = self.counts >= self.args.stable_steps
        self._update_co_motion(positions, eef_pos, eef_quat, gripper_command, lift, distance)
        confirmed = contact_valid | self.co_motion_valid
        # Preserve conservative handling of a second current contact candidate,
        # including disagreement between the two branches about the object.
        candidates = eligible | self.co_motion_valid
        if self._event is None and confirmed.any():
            if np.count_nonzero(candidates) > 1:
                self._event = ("ambiguous_pick", None)
            else:
                picked = int(np.flatnonzero(confirmed)[0])
                self._event = ("pick_complete", picked)
                self.trigger = ("both" if contact_valid[picked] and self.co_motion_valid[picked]
                                else "contact" if contact_valid[picked] else "co_motion")
        reason, picked = self._event or (None, None)
        return reason, picked, lift, distance

    def _update_co_motion(self, positions, eef_pos, eef_quat, gripper_command, lift, distance):
        self.co_motion_valid[:] = False
        self.co_motion_relative_drift[:] = 0
        self.co_motion_object_rise[:] = 0
        self.co_motion_eef_rise = 0.0
        self.co_motion_window_ready = False
        self.gripper_command_valid = gripper_command is not None
        if self.gripper_command_valid and not np.isfinite(gripper_command):
            raise ValueError("Gripper command must be finite")
        # Positive is the LIBERO/Panda close command, not proof of actual closure.
        self.gripper_close_command = self.gripper_command_valid and gripper_command > 0
        if not self.args.enable_co_motion or eef_quat is None or not self.gripper_command_valid:
            self.co_motion_counts[:] = 0
            self._history.clear()
            return
        rotation = _rotation_from_xyzw(eef_quat)
        relative_local = (positions - eef_pos) @ rotation
        self._history.append((positions.copy(), eef_pos.copy(), relative_local))
        candidate = (self.gripper_close_command & (lift >= self.args.lift_height)
                     & (distance <= self.args.co_motion_max_eef_distance))
        self.co_motion_counts = np.where(candidate, self.co_motion_counts + 1, 0).astype(np.int32)
        first_positions, first_eef, first_relative = self._history[0]
        relatives = np.stack([item[2] for item in self._history])
        self.co_motion_relative_drift = np.linalg.norm(relatives - first_relative, axis=2).max(axis=0)
        self.co_motion_object_rise = positions[:, 2] - first_positions[:, 2]
        self.co_motion_eef_rise = float(eef_pos[2] - first_eef[2])
        self.co_motion_window_ready = len(self._history) == self.args.co_motion_steps
        if self.co_motion_window_ready:
            self.co_motion_valid = (
                (self.co_motion_counts >= self.args.co_motion_steps)
                & (self.co_motion_relative_drift <= self.args.co_motion_max_relative_drift)
                & (self.co_motion_object_rise >= self.args.co_motion_min_rise)
                & (self.co_motion_eef_rise >= self.args.co_motion_min_rise)
            )

    def evidence(self):
        return {
            "contact_valid": self.counts >= self.args.stable_steps,
            "co_motion_candidate_count": self.co_motion_counts.copy(),
            "co_motion_valid": self.co_motion_valid.copy(),
            "co_motion_relative_drift": self.co_motion_relative_drift.copy(),
            "co_motion_object_rise": self.co_motion_object_rise.copy(),
            "co_motion_eef_rise": np.asarray(self.co_motion_eef_rise),
            "co_motion_window_ready": np.asarray(self.co_motion_window_ready),
            "gripper_command_valid": np.asarray(self.gripper_command_valid),
            "gripper_close_command": np.asarray(self.gripper_close_command),
        }


class PickEvidence:
    """Read simulator objects for labeling or evaluation only."""

    def __init__(self, env):
        self.env = env
        self.base = env.env
        # Include ALL movable objects, including unexpected objects/destinations.
        self.object_names = sorted(self.base.objects_dict)
        if not self.object_names:
            raise ValueError("Scene has no movable objects")
        self.body_ids = [self.base.obj_body_id[name] for name in self.object_names]
        if not callable(getattr(self.base, "_check_grasp", None)):
            raise RuntimeError("Stable pick detection requires robosuite _check_grasp")
        self.gripper = self.env.robots[0].gripper

    def positions(self):
        return self.env.sim.data.body_xpos[self.body_ids].copy()

    def contacts(self):
        return np.asarray([
            self.base._check_grasp(self.gripper, self.base.objects_dict[name])
            for name in self.object_names
        ], dtype=bool)


class SimulatorReader(PickEvidence):
    """Read oracle labeling evidence separately from the model's inputs."""

    def __init__(self, env, args, image_tools, quat2axisangle):
        super().__init__(env)
        self.args = args
        self.image_tools = image_tools
        self.quat2axisangle = quat2axisangle

    def read(self, obs):
        def image(key):
            # Exactly the main_cf.py orientation, padding and uint8 conversion.
            img = np.ascontiguousarray(obs[key][::-1, ::-1])
            return self.image_tools.convert_to_uint8(self.image_tools.resize_with_pad(
                img, self.args.resize_size, self.args.resize_size))

        eef_pos = np.asarray(obs["robot0_eef_pos"]).copy()
        eef_quat = np.asarray(obs["robot0_eef_quat"]).copy()
        ee_state = np.concatenate((eef_pos, self.quat2axisangle(eef_quat.copy())))
        gripper_state = np.asarray(obs["robot0_gripper_qpos"]).copy()
        proprio = np.concatenate((ee_state, gripper_state))
        if proprio.shape != (8,):
            raise ValueError("Expected main_cf.py's 8D proprio, got {}".format(proprio.shape))
        sim = self.env.sim
        positions = self.positions()
        # MuJoCo body_xquat is wxyz; observation robot0_eef_quat is xyzw.
        quats = sim.data.body_xquat[self.body_ids].copy()
        if not all(np.isfinite(value).all() for value in (proprio, positions, quats, eef_quat)):
            raise ValueError("Non-finite robot/object observation")
        grasped = self.contacts()
        return {
            "image": image("agentview_image"),
            "wrist_image": image("robot0_eye_in_hand_image"),
            "state": proprio,
            "states": np.asarray(self.env.get_sim_state()).copy(),
            "robot_states": np.concatenate((gripper_state, eef_pos, eef_quat)),
            "obs/ee_states": ee_state,
            "obs/ee_pos": eef_pos,
            "obs/ee_ori": ee_state[3:],
            "obs/eef_quat": eef_quat,
            "obs/gripper_states": gripper_state,
            "obs/joint_states": np.asarray(obs["robot0_joint_pos"]).copy(),
            "label_evidence/object_positions": positions,
            "label_evidence/object_quaternions_wxyz": quats,
            "label_evidence/grasp_contact": grasped,
            "sim_time": np.asarray(sim.data.time),
        }


class EpisodeWriter:
    """Incremental HDF5 writer with explicit committed transition counts.

    actions[t] takes observation[t] to observation[t+1]. Aliases are HDF5 hard
    links, so LIBERO obs names do not duplicate the two image streams on disk.
    """

    def __init__(self, group, metadata):
        self.group = group
        group.attrs.update(metadata)
        group.attrs.update({"status": "collecting", "end_reason": "incomplete",
                            "pick_valid": False, "actual_picked_object_id": "",
                            "pick_trigger": "",
                            "pick_matches_prompt": -1, "num_samples": 0,
                            "num_observations": 0, "num_env_steps": 0,
                            "first_pick_observation_index": -1,
                            "first_picked_object_id": "", "first_pick_trigger": "",
                            "pick_end_observation_index": -1,
                            "episode_end_observation_index": -1,
                            "post_pick_steps": 0, "pick_tail_stop_reason": "",
                            "task_success_evaluated": False})
        self.observation_paths = []
        self.transition_paths = ("actions", "rewards", "dones", "policy_query_id", "policy_query_step")
        for path, shape, dtype in (("actions", (7,), np.float64), ("rewards", (), np.float64),
                                   ("dones", (), bool), ("policy_query_id", (), np.int64),
                                   ("policy_query_step", (), np.int64)):
            group.create_dataset(path, shape=(0,) + shape, maxshape=(None,) + shape, dtype=dtype, chunks=True)
        group.create_group("policy_queries")

    def _append(self, path, value):
        value = np.asarray(value)
        if path not in self.group:
            parent, _, name = path.rpartition("/")
            target = self.group.require_group(parent) if parent else self.group
            target.create_dataset(name, shape=(0,) + value.shape, maxshape=(None,) + value.shape,
                                  dtype=value.dtype, chunks=(1,) + value.shape,
                                  compression="gzip", compression_opts=1)
        ds = self.group[path]
        if ds.shape[1:] != value.shape:
            raise ValueError("Shape changed for {}: {} -> {}".format(path, ds.shape[1:], value.shape))
        ds.resize(ds.shape[0] + 1, axis=0)
        ds[-1] = value

    def start(self, snapshot, object_names, model_xml):
        self.observation_paths = list(snapshot)
        for path, value in snapshot.items():
            self._append(path, value)
        obs = self.group.require_group("obs")
        for alias, source in (("agentview_rgb", "image"), ("eye_in_hand_rgb", "wrist_image")):
            obs[alias] = self.group[source]
        self.group.create_dataset("object_names", data=np.asarray(object_names, dtype=h5py.string_dtype()))
        self.group.attrs["model_file"] = model_xml
        self.group.attrs["num_observations"] = 1
        self.group.file.flush()

    def query(self, actions, planned_execution_steps=None):
        queries = self.group["policy_queries"]
        query_id = len(queries)
        query = queries.create_group("query_{:06d}".format(query_id))
        query.create_dataset("actions", data=actions)
        query.attrs.update({"observation_index": int(self.group.attrs["num_samples"]),
                            "planned_execution_steps": (len(actions) if planned_execution_steps is None
                                                        else planned_execution_steps),
                            "executed_steps": 0})
        return query_id

    def transition(self, action, reward, done, query_id, query_step, snapshot):
        # Commit the count only after both sides of a transition have been saved.
        for path, value in snapshot.items():
            self._append(path, value)
        for path, value in zip(self.transition_paths, (action, reward, done, query_id, query_step)):
            self._append(path, value)
        n = int(self.group.attrs["num_samples"]) + 1
        self.group.attrs["num_samples"] = n
        self.group.attrs["num_observations"] = n + 1
        self.group["policy_queries/query_{:06d}".format(query_id)].attrs["executed_steps"] = query_step + 1
        self.group.file.flush()

    def record_pick_event(self, picked_object, pick_trigger):
        """Persist the first committed unique-pick event, even if its tail later fails."""
        if int(self.group.attrs["first_pick_observation_index"]) >= 0:
            return
        self.group.attrs.update({
            "first_pick_observation_index": int(self.group.attrs["num_samples"]),
            "first_picked_object_id": picked_object, "first_pick_trigger": pick_trigger,
        })
        self.group.file.flush()

    def finish(self, reason, picked_object=None, error=None, *, pick_trigger="", pick_tail_stop_reason=""):
        # If capture failed after env.step, retain only complete transitions.
        # num_env_steps still records that an unrecorded step was attempted.
        n = int(self.group.attrs["num_samples"])
        n_obs = int(self.group.attrs["num_observations"])
        for path in self.observation_paths:
            if path in self.group:
                self.group[path].resize(n_obs, axis=0)
        for path in self.transition_paths:
            self.group[path].resize(n, axis=0)
        valid = reason == "pick_complete" and picked_object is not None
        if valid:
            self.record_pick_event(picked_object, pick_trigger)
        first_pick = int(self.group.attrs["first_pick_observation_index"])
        if first_pick >= 0 and reason in ("error", "interrupted"):
            pick_tail_stop_reason = reason
        self.group.attrs.update({
            "status": "complete" if reason not in ("error", "interrupted") else reason,
            "end_reason": reason, "pick_valid": valid,
            "actual_picked_object_id": picked_object if valid else "",
            "pick_trigger": pick_trigger if valid else "",
            "pick_matches_prompt": int(picked_object == self.group.attrs["requested_object_id"]) if valid else -1,
            "pick_end_observation_index": first_pick if valid else -1,
            "episode_end_observation_index": n if n_obs else -1,
            "post_pick_steps": n - first_pick if first_pick >= 0 else 0,
            "pick_tail_stop_reason": pick_tail_stop_reason,
            "error": error or "",
        })
        self.group.file.flush()


def _add_evidence(snapshot, detector, *, initial=False, action=None):
    if initial:
        lift = np.zeros(len(detector.initial_z))
        distance = np.linalg.norm(snapshot["label_evidence/object_positions"] - snapshot["obs/ee_pos"], axis=1)
        reason, picked = None, None
    else:
        reason, picked, lift, distance = detector.update(
            snapshot["label_evidence/object_positions"], snapshot["label_evidence/grasp_contact"],
            snapshot["obs/ee_pos"], eef_quat=snapshot["obs/eef_quat"],
            gripper_command=action[6] if action is not None else None)
    snapshot["label_evidence/lift_height"] = lift
    snapshot["label_evidence/eef_distance"] = distance
    snapshot["label_evidence/stable_count"] = detector.counts.copy()
    for key, value in detector.evidence().items():
        snapshot["label_evidence/" + key] = value
    return reason, picked


def guidance_query_key(split_group_id, repeat_id, step):
    """Same sampling noise across prompts and policies, independent of rollout order."""
    tag = "{}/{}/{}".format(split_group_id, int(repeat_id), step)
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _guidance_query_key(group, step):
    return guidance_query_key(group.attrs["split_group_id"], group.attrs["repeat_id"], step)


def collect_episode(env, client, initial_state, writer, args, reader_factory, *, paired_noise=False):
    """Run one natural rollout; preserve failures separately from valid picks."""
    group = writer.group
    try:
        if args.low_load:
            _check_linux_host()
        client.reset()
        env.reset()
        obs = env.set_init_state(initial_state)
        group.create_dataset("source_init_state", data=np.asarray(initial_state))
        # Stabilization is outside the policy trajectory; all policy steps,
        # including no-ops, are kept after this point.
        for _ in range(args.num_steps_wait):
            obs, _, done, _ = env.step(DUMMY_ACTION)
            if done:
                writer.finish("invalid_initial")
                return "invalid_initial"
        reader = reader_factory(env)
        names = reader.object_names
        if group.attrs["requested_object_id"] not in names:
            raise ValueError("Requested object is not a movable object in this scene")
        snapshot = reader.read(obs)
        detector = StablePickDetector(snapshot["label_evidence/object_positions"], args)
        _add_evidence(snapshot, detector, initial=True)
        writer.start(snapshot, names, env.sim.model.get_xml())
        chunk, query_id, query_step, query_limit = None, -1, 0, 0
        pending_pick = None
        for step in range(args.max_steps):
            if chunk is None or query_step >= query_limit:
                if args.low_load:
                    # Yield wall time without stepping MuJoCo or inserting no-ops.
                    time.sleep(0.25)
                    _check_linux_host()
                element = {"observation/image": snapshot["image"],
                           "observation/wrist_image": snapshot["wrist_image"],
                           "observation/state": snapshot["state"],
                           "prompt": group.attrs["collection_prompt"]}
                if paired_noise:
                    element["guidance_query_key"] = _guidance_query_key(group, step)
                chunk = np.asarray(client.infer(element)["actions"])
                if chunk.ndim == 1:
                    chunk = chunk.reshape(1, -1)
                if chunk.ndim != 2 or chunk.shape[1] != 7 or not len(chunk) or not np.isfinite(chunk).all():
                    raise ValueError("Policy actions must be a finite nonempty (H, 7) array")
                query_limit = min(args.replan_steps, len(chunk))
                query_id = writer.query(chunk, planned_execution_steps=query_limit)
                if paired_noise:
                    group["policy_queries/query_{:06d}".format(query_id)].attrs["guidance_query_key"] = (
                        element["guidance_query_key"])
                query_step = 0
            action = chunk[query_step].copy()
            obs, reward, done, _ = env.step(action.tolist())
            group.attrs["num_env_steps"] = step + 1
            snapshot = reader.read(obs)
            reason, picked_index = _add_evidence(snapshot, detector, action=action)
            writer.transition(action, reward, done, query_id, query_step, snapshot)
            query_step += 1
            if reason == "ambiguous_pick":
                writer.finish(reason)
                return reason
            if reason == "pick_complete" and pending_pick is None:
                pending_pick = (names[picked_index], detector.trigger)
                writer.record_pick_event(*pending_pick)
            if pending_pick is not None:
                # Keep the first event even if the object drops during this tail.
                # Return at the query boundary, before another inference can occur.
                stop_reason = None
                if done:
                    stop_reason = "env_done"
                elif not args.finish_query_after_pick:
                    stop_reason = "immediate"
                elif query_step >= query_limit:
                    stop_reason = "query_complete"
                elif step + 1 >= args.max_steps:
                    stop_reason = "max_steps"
                if stop_reason is not None:
                    writer.finish("pick_complete", pending_pick[0], pick_trigger=pending_pick[1],
                                  pick_tail_stop_reason=stop_reason)
                    return "pick_complete"
            if done:
                writer.finish("env_done_before_pick")
                return "env_done_before_pick"
        writer.finish("no_pick_timeout")
        return "no_pick_timeout"
    except KeyboardInterrupt:
        writer.finish("interrupted", error="KeyboardInterrupt")
        raise
    except Exception as exc:
        writer.finish("error", error="{}: {}".format(type(exc).__name__, exc))
        logging.exception("Collection failed for %s", group.name)
        if args.stop_on_error or args.low_load:
            raise
        return "error"


def collect_pick_data(args: Args) -> None:
    _validate_args(args)
    if args.low_load:
        _check_linux_host()
        logging.info("Low-load collection: 250 ms pause per policy query, stop on error, Linux checks=%s",
                     sys.platform.startswith("linux"))
    # Reuse main_cf's server validation and proprio conversion, without changing
    # its evaluator or enabling its placement-based termination conditions.
    if __package__:
        from . import main_cf as main
    else:
        import main_cf as main

    np.random.seed(args.seed)
    suite = main.benchmark.get_benchmark_dict()[args.task_suite_name]()
    args = dataclasses.replace(args, task_suite_name=suite.name)
    conditions = main._load_custom_conditions_db(suite.name)
    specs = main._task_metrics.load_task_metadata(Path(main.get_libero_path("conditions")), suite.name, conditions)
    task_ids = _select_ids(args.task_ids, suite.n_tasks)
    # Validate all selections and requested identities before starting a run.
    jobs = []
    for task_id in task_ids:
        task = suite.get_task(task_id)
        task_key = task.problem_folder + "/" + task.bddl_file
        spec = specs[task_key]
        states = suite.get_task_init_states(task_id)
        init_ids = _select_ids(args.init_state_ids, len(states), args.init_state_start, args.num_init_states)
        prompt, requested = _resolve_prompt(task, spec, args)
        if requested not in [c.split()[1] for c in spec["conditions"]]:
            raise ValueError("Requested object must belong to the task's candidate catalog")
        jobs.append((task_id, task, task_key, spec, states, init_ids, prompt, requested))

    client = main._websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    server_metadata = client.get_server_metadata()
    paired_noise = isinstance(server_metadata, dict) and server_metadata.get("guidance_rng") == "per_query_v1"
    if paired_noise:
        if args.replan_steps != 5:
            raise ValueError("Guided pick evaluation requires replan_steps=5")
        server_scene = server_metadata.get("scene_id")
        # Only older two-prompt services advertise an instruction whitelist.
        legacy_prompts = server_metadata.get("guidance_prompts")
        for _, _, _, spec, _, _, prompt, requested in jobs:
            source = spec["original_training"]
            if ((server_scene is not None and server_scene != source["suite"] + "/" + source["task"])
                    or (legacy_prompts is not None and legacy_prompts.get(requested) != prompt)):
                raise ValueError("Requested scene, object or prompt differs from the guided scorer")
    policy_mode = main._resolve_policy_mode(server_metadata, args.expected_policy_mode)
    modality = main._resolve_input_modality(server_metadata, args.expected_modality)
    model_name = main._resolve_model_name(server_metadata, args.model_name)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.output_path or Path("datasets/libero_cf_pick") / model_name / (suite.name + "-" + timestamp + ".hdf5")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Saving pick trajectories to %s", path.resolve())
    counts = {}
    # Exclusive creation: never overwrite an earlier collection.
    with h5py.File(path, "x") as handle:
        handle.attrs.update({
            "schema_version": SCHEMA_VERSION, "detector_version": DETECTOR_VERSION,
            "collection_stop_mode": ("finish_query_after_pick" if args.finish_query_after_pick
                                     else "immediate_pick"),
            "created_at_utc": timestamp, "run_status": "collecting",
            "config_json": _json(dataclasses.asdict(args)), "server_metadata_json": _json(server_metadata),
            "input_modality": modality or "unknown", "policy_mode": policy_mode or "unknown",
            "model_name": model_name, "suite": suite.name,
            "alignment": "actions[t]: observation[t] -> observation[t+1]; T actions, T+1 observations",
            "image_transform": "main_cf.py: raw[::-1,::-1], resize_with_pad, uint8; RGB HWC",
            "state_layout": "eef_xyz[3], eef_axisangle[3], gripper_qpos[2]",
            "robot_states_layout": "gripper_qpos[2], eef_xyz[3], eef_quat_xyzw[4]",
            "states_layout": "robosuite flattened MuJoCo state: time,qpos,qvel; not a full controller/RNG checkpoint",
            "action_representation": "OSC_POSE controller command[7]; server output, no extra normalization",
            "label_evidence_usage": "oracle labels only; not policy/Scorer inputs",
            "policy_rng_recorded": paired_noise,
        })
        data = handle.create_group("data")
        try:
            for task_id, task, task_key, spec, states, init_ids, prompt, requested in jobs:
                if args.low_load:
                    _check_linux_host()
                bddl_path = Path(main.get_libero_path("bddl_files")) / task_key
                bddl_text = bddl_path.read_text(encoding="utf-8")
                # No segmentation is needed. The two RGB cameras match main_cf.
                env = main.OffScreenRenderEnv(bddl_file_name=str(bddl_path),
                                              camera_heights=args.render_size, camera_widths=args.render_size,
                                              horizon=args.max_steps + args.num_steps_wait + 1)
                try:
                    for init_id in init_ids:
                        initial_state = np.asarray(states[init_id], dtype=np.float64)
                        state_hash = hashlib.sha256(initial_state.astype("<f8").tobytes()).hexdigest()
                        for repeat_id in range(args.repeats_per_init):
                            if args.low_load:
                                logging.info("Starting demo_%d task=%d init=%d repeat=%d",
                                             len(data), task_id, init_id, repeat_id)
                            # Keep the environment seed fixed for repeats of an
                            # init state; server-side sampling noise is independent.
                            env.seed(args.seed)
                            group = data.create_group("demo_{}".format(len(data)))
                            scene_id = spec["original_training"]["suite"] + "/" + spec["original_training"]["task"]
                            writer = EpisodeWriter(group, {
                                "trajectory_id": group.name.rsplit("/", 1)[-1], "scene_id": scene_id,
                                "task_id": task_id, "task_key": task_key, "task_name": task.name,
                                "init_state_id": init_id, "repeat_id": repeat_id, "env_seed": args.seed,
                                "init_state_sha256": state_hash,
                                "split_group_id": scene_id + "/" + state_hash,
                                "init_states_file": task.problem_folder + "/" + task.init_states_file,
                                "collection_prompt": prompt, "original_prompt": task.language,
                                "requested_object_id": requested, "task_spec_json": _json(spec),
                                "bddl_file_content": bddl_text,
                                "bddl_sha256": hashlib.sha256(bddl_text.encode("utf-8")).hexdigest(),
                                "control_freq": env.env.control_freq,
                                "controller_config_json": _controller_config_json(env.robots[0]),
                            })
                            try:
                                reason = collect_episode(env, client, initial_state, writer, args,
                                    lambda current_env: SimulatorReader(current_env, args, main.image_tools, main._quat2axisangle),
                                    paired_noise=paired_noise)
                            finally:
                                if args.save_video:
                                    _save_episode_video(group, path.with_name(path.stem + "_videos"))
                            counts[reason] = counts.get(reason, 0) + 1
                            data.attrs["num_demos"] = len(data)
                            data.attrs["total"] = sum(int(g.attrs["num_samples"]) for g in data.values())
                            handle.attrs["summary_json"] = _json(counts)
                            handle.flush()
                            logging.info("task=%s init=%d repeat=%d steps=%d end=%s picked=%s",
                                         task.name, init_id, repeat_id, group.attrs["num_samples"], reason,
                                         group.attrs["actual_picked_object_id"] or "unknown")
                finally:
                    env.close()
            handle.attrs["run_status"] = "complete_with_errors" if counts.get("error") else "complete"
        except BaseException:
            handle.attrs["run_status"] = "interrupted_or_error"
            raise
        finally:
            data.attrs["num_demos"] = len(data)
            data.attrs["total"] = sum(int(g.attrs.get("num_samples", 0)) for g in data.values())
            final_counts = {}
            for group in data.values():
                reason = group.attrs.get("end_reason", "incomplete")
                final_counts[reason] = final_counts.get(reason, 0) + 1
            handle.attrs["summary_json"] = _json(final_counts)
            handle.flush()
    logging.info("Collection finished: %s; %s", path.resolve(), counts)


if __name__ == "__main__":
    import tyro

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tyro.cli(collect_pick_data)
