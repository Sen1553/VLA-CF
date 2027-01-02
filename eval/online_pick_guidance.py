"""Full-episode LIBERO evaluation with a latched, client-side guidance stop."""

from collections import deque
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import collect_pick_data as picks
else:
    import collect_pick_data as picks


STOP_TAGS = {"pick_complete": "pick", "first_close": "close"}


class PickStop:
    """Latch after the first executed close command or a stable lift (metres)."""

    def __init__(self, initial_z, mode="pick_complete"):
        if mode not in STOP_TAGS:
            raise ValueError("Unknown guidance stop mode: " + str(mode))
        self.mode = mode
        self.previous_z = float(initial_z)
        self.floor = None
        self.recent = deque(maxlen=5)
        self.stop_step = None

    def update(self, step, gripper_qpos, command, eef_z):
        """Return True only on the transition, after executing action step."""
        if self.stop_step is not None:
            return False
        if self.mode == "first_close":
            if not np.isfinite(command):
                raise ValueError("Expected a finite gripper command")
            if command > 0:
                self.stop_step = step
                return True
            return False
        fingers = np.asarray(gripper_qpos, dtype=float)
        if fingers.shape != (2,) or not np.isfinite([*fingers, command, eef_z, self.previous_z]).all():
            raise ValueError("Expected finite Panda finger positions, gripper command and EEF height")
        previous_z, self.previous_z = self.previous_z, float(eef_z)
        if command <= 0:
            self.floor = None
            self.recent.clear()
            return False
        self.floor = min(previous_z if self.floor is None else self.floor, self.previous_z)
        width = abs(fingers[0] - fingers[1])
        self.recent.append((width, self.previous_z))
        if len(self.recent) < self.recent.maxlen:
            return False
        openings, heights = zip(*self.recent)
        if (min(openings) >= 0.003 and max(openings) <= 0.075
                and max(openings) - min(openings) <= 0.002
                and min(heights) - self.floor >= 0.030):
            self.stop_step = step
            return True
        return False


class FirstPickMetric:
    """The collector's simulator reference, independent of the online switch."""

    def __init__(self, env, target):
        self.target = target
        self.evidence = picks.PickEvidence(env)
        if target not in self.evidence.object_names:
            raise ValueError("Missing requested object in simulation: " + target)
        self.detector = picks.StablePickDetector(self.evidence.positions(), picks.Args())
        self.step = self.picked = None
        self.outcome = "no_pick"

    def observe(self, step, obs, command):
        if self.step is not None:
            return
        reason, index, _, _ = self.detector.update(
            self.evidence.positions(), self.evidence.contacts(), obs["robot0_eef_pos"],
            eef_quat=obs["robot0_eef_quat"], gripper_command=command)
        if reason:
            self.step = step
            if index is None:
                self.outcome = "ambiguous"
            else:
                self.picked = self.evidence.object_names[index]
                self.outcome = "correct" if self.picked == self.target else "wrong"


SERVER_SETTINGS = (
    "guidance", "guidance_axes", "guidance_normalization", "guidance_strength",
    "guidance_max_time", "guidance_rng", "guidance_stop", "sampling_num_steps",
    "scorer_state_mode", "scorer_sha256", "seed",
)


def check_step_limit(limit, mode):
    if type(limit) is not int or limit < 0 or limit % 5 or (limit and mode != "first_close"):
        raise ValueError("guidance_max_steps must be 0 or a positive multiple of 5 with first_close")


def effective_settings(server, guidance_stop, guidance_max_steps=0):
    """Keep the wire handshake intact. The client decides when to disable guidance."""
    settings = {key: server[key] for key in SERVER_SETTINGS}
    if guidance_stop not in STOP_TAGS:
        raise ValueError("Unknown guidance stop mode: " + str(guidance_stop))
    settings["guidance_stop"] = "client_" + guidance_stop + "_v1"
    check_step_limit(guidance_max_steps, guidance_stop)
    if guidance_max_steps:
        settings["guidance_max_steps"] = guidance_max_steps
    return settings


def check_server(args, server, outcome_metrics_enabled):
    if not outcome_metrics_enabled or args.replan_steps != 5:
        raise ValueError("Online pick evaluation needs CF Object/Spatial/OOD, custom conditions and 5-step replanning")
    if (not isinstance(server, dict) or not all(k in server for k in SERVER_SETTINGS)
            or server.get("guidance_stop") != "client_pick_complete_v1"
            or server.get("guidance_rng") != "per_query_v1"
            or server.get("guidance_axes") not in ("xy", "xyz")
            or server.get("guidance_normalization") not in ("unit", "capped")
            or server.get("scorer_state_mode") != "none"
            or server.get("input_modality") != "vision_language"
            or server.get("sampling_num_steps") != 10):
        raise ValueError("Expected the updated pick_scorer.serve_guided and a state-free Scorer")
    check_step_limit(getattr(args, "guidance_max_steps", 0), getattr(args, "guidance_stop", None))
    expected = getattr(args, "expected_guidance_strength", None)
    if expected is not None and server["guidance_strength"] != expected:
        raise ValueError(f"Expected guidance strength {expected}, got {server['guidance_strength']}")
    checkpoint = getattr(args, "expected_scorer_sha256", None)
    if checkpoint is not None and server["scorer_sha256"] != checkpoint:
        raise ValueError("Wrong Scorer checkpoint on the guidance server")
    arm = args.guidance_arm
    if arm == "auto":
        arm = "guided" if server["guidance_strength"] > 0 else "baseline"
    if arm not in ("baseline", "guided"):
        raise ValueError("Choose auto, baseline, guided or paired for guidance_arm")
    oracle = getattr(args, "oracle_plan", None) is not None
    if oracle != (server["guidance"] == "oracle_xy") or (oracle and args.guidance_arm != "guided"):
        raise ValueError("Oracle XY requires the dedicated Train6 diagnostic and server")
    mode = "oracle_xy" if oracle else "direct_" + server["guidance_axes"]
    if arm == "guided" and not (server["guidance_strength"] > 0 and server["guidance"] == mode):
        raise ValueError("Guided evaluation requires a positive --strength on the server")
    return arm


def output_tags(args, server, arm):
    """Name both arms from the actual server configuration, including a disabled baseline."""
    def number(value):
        # Keep distinct settings distinct while spelling 5.0 as 5.
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Invalid guidance setting")
        return str(int(value)) if value.is_integer() else str(value)

    strength = number(server["guidance_strength"])
    policy_seed = int(server["seed"])
    seed = f"seed{policy_seed}"
    if args.seed != policy_seed:
        seed += f"_env{args.seed}"
    prefix = f'{server["guidance_axes"]}_{server["guidance_normalization"]}'
    stop_tag = STOP_TAGS[args.guidance_stop]
    if getattr(args, "guidance_max_steps", 0):
        stop_tag += f"_h{args.guidance_max_steps}"
    suffix = (f't{number(server["guidance_max_time"])}_n{int(server["sampling_num_steps"])}'
              f'_k{args.replan_steps}_{seed}_{stop_tag}')
    group = f"{prefix}_s{strength}_{suffix}"
    # The baseline uses the unmodified sampler even when its server has a
    # positive strength. Keep the comparison value for exported media.
    tag = group
    if arm == "baseline" and strength != "0":
        tag = f"{prefix}_s0_vs{strength}_{suffix}"
    return group, f"{arm}_{tag}"


class OnlineEpisode:
    def __init__(self, arm, spec, initial_state, scene_restriction=None, *, guidance_stop="pick_complete",
                 guidance_max_steps=0):
        check_step_limit(guidance_max_steps, guidance_stop)
        source = spec["original_training"]
        scene = source["suite"] + "/" + source["task"]
        if scene_restriction not in (None, scene):
            raise ValueError("Scene differs from the guided server restriction")
        digest = hashlib.sha256(np.asarray(initial_state, dtype="<f8").tobytes()).hexdigest()
        self.group = scene + "/" + digest
        self.arm = arm
        self.guidance_stop = guidance_stop
        self.guidance_max_steps = guidance_max_steps
        self.guided_steps = 0
        self.target = spec["following_condition"].split()[1]
        self.queries = []
        self.stop = self.metric = None
        self.discarded = 0
        self.initial_observation_sha256 = None

    def begin(self, env, obs):
        # Pairing audit only, after settling, before the first policy action.
        # Deliberately omit the prompt, object labels and simulator state.
        fields = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
                  "robot0_eef_quat", "robot0_gripper_qpos")
        if all(key in obs for key in fields):
            digest = hashlib.sha256()
            for key in fields:
                value = np.ascontiguousarray(obs[key])
                digest.update(str((key, value.shape, value.dtype.str)).encode())
                digest.update(value.tobytes())
            self.initial_observation_sha256 = digest.hexdigest()
        self.stop = PickStop(obs["robot0_eef_pos"][2], self.guidance_stop)
        self.metric = FirstPickMetric(env, self.target)

    def request(self, step):
        # No simulator evidence, pick labels or target identity enter the request.
        # The cap falls on a query boundary. Do not change the close detector:
        # both arms must still flush the action queue at the first close.
        within_limit = not self.guidance_max_steps or step < self.guidance_max_steps
        fields = {
            "guidance_enabled": self.arm == "guided" and self.stop.stop_step is None and within_limit,
            "guidance_query_key": picks.guidance_query_key(self.group, 0, step),
        }
        self.queries.append(dict(fields, step=step))
        return fields

    def after_action(self, step, obs, command, action_plan):
        if self.queries[-1]["guidance_enabled"]:
            self.guided_steps += 1
        if self.stop.update(step, obs["robot0_gripper_qpos"], command, obs["robot0_eef_pos"][2]):
            # Replan on the very next step in both arms. This drops even a
            # partial guided chunk, without changing the first-pick metric.
            self.discarded = len(action_plan)
            action_plan.clear()
        self.metric.observe(step, obs, command)

    def result(self, task, init, metrics):
        valid = metrics["status"] == "valid"
        stop = self.stop.stop_step if self.stop else None
        picked = self.metric.step if self.metric else None
        if self.arm == "baseline":
            reason = "baseline"
        elif stop is not None and (not self.guidance_max_steps or stop < self.guidance_max_steps):
            reason = self.guidance_stop
        elif self.guidance_max_steps and self.guided_steps == self.guidance_max_steps:
            reason = "max_steps"
        else:
            reason = "episode_end"
        return dict(
            arm=self.arm, task_id=task, init_state_id=init, split_group_id=self.group,
            initial_observation_sha256=self.initial_observation_sha256,
            guidance_stop=self.guidance_stop,
            **({"guidance_max_steps": self.guidance_max_steps} if self.guidance_max_steps else {}),
            guided_steps=self.guided_steps, guidance_end_reason=reason,
            status=metrics["status"], requested_object=self.target,
            first_pick=self.metric.outcome if valid else None,
            picked_object=self.metric.picked if self.metric else None,
            reference_step=picked, stop_step=stop, discarded_actions=self.discarded,
            stop_minus_reference_steps=stop - picked if stop is not None and picked is not None else None,
            following_success=bool(metrics["following"]["success"]) if valid else None,
            guided_queries=sum(q["guidance_enabled"] for q in self.queries),
            post_stop_queries=sum(q["step"] > stop for q in self.queries) if stop is not None else 0)


def _summary(rows):
    def rate(count):
        return count / len(rows) if rows else None

    counts = {key: sum(r["first_pick"] == key for r in rows)
              for key in ("correct", "wrong", "no_pick", "ambiguous")}
    return dict(
        episodes=len(rows), **counts, correct_first_pick_rate=rate(counts["correct"]),
        following_success_rate=rate(sum(r["following_success"] for r in rows)),
        stop_count=sum(r["stop_step"] is not None for r in rows),
        stop_without_reference=sum(r["stop_step"] is not None and r["reference_step"] is None for r in rows),
        reference_without_stop=sum(r["stop_step"] is None and r["reference_step"] is not None for r in rows),
        post_stop_queries=sum(r["post_stop_queries"] for r in rows))


def run_pair(args, evaluate):
    """Run two serial arms. Compare only jointly valid episodes on identical inputs."""
    # Fail on a disabled or out-of-date server before spending time on a baseline.
    runs = {arm: evaluate(dataclasses.replace(args, guidance_arm=arm))
            for arm in ("guided", "baseline")}
    baseline, guided = runs["baseline"], runs["guided"]
    if baseline["settings"] != guided["settings"]:
        raise ValueError("Guidance server settings changed between arms")
    left, right = baseline["episodes"], guided["episodes"]
    if not left or len(left) != len(right):
        raise ValueError("Missing paired episodes")
    pairs = []
    for b, g in zip(left, right):
        if any(b[k] != g[k] for k in ("task_id", "init_state_id", "split_group_id", "requested_object")):
            raise ValueError("Different task, initial state or requested object between arms")
        if b["status"] == g["status"] == "valid":
            pairs.append((b, g))
    report = dict(
        settings=guided["settings"], requested=len(left), valid_pairs=len(pairs),
        excluded=len(left) - len(pairs),
        baseline=_summary([b for b, _ in pairs]), guided=_summary([g for _, g in pairs]),
        wrong_to_correct=sum(b["first_pick"] == "wrong" and g["first_pick"] == "correct" for b, g in pairs),
        correct_to_wrong=sum(b["first_pick"] == "correct" and g["first_pick"] == "wrong" for b, g in pairs),
        directories={arm: run["directory"] for arm, run in runs.items()})
    path = Path(guided["directory"]) / "paired_guidance.json"
    print(json.dumps(report, indent=2))
    report["episodes"] = {arm: run["episodes"] for arm, run in runs.items()}
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Paired guidance report:", path)
