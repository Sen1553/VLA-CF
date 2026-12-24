"""Client-side CAG/PSG controls and grasp metrics for the local CF condition catalog."""

from collections import Counter
import hashlib
import json
import math
import os

import numpy as np

if __package__:
    from . import online_pick_guidance as online
else:
    import online_pick_guidance as online


def settings(args, server, conditions, tasks):
    """Validate the new handshake separately from OpenVLA's CAG and the pick scorer."""
    if not isinstance(server, dict):
        raise ValueError("Missing inference method metadata")
    method = server.get("inference_method")
    if method not in ("psg", "psg_g", "psg_d", "cag_tf") or (
        args.expected_method is not None and args.expected_method != method
    ):
        raise ValueError(f"Expected method {args.expected_method!r}, server reported {method!r}")
    if not tasks or not conditions or args.replan_steps != 5:
        raise ValueError("CAG/PSG needs CF Object/Spatial/OOD, custom conditions and 5-step replanning")
    if (
        args.guidance_arm != "auto"
        or args.guidance_stop is not None
        or args.guidance_max_steps
        or args.expected_guidance_strength is not None
        or args.expected_scorer_sha256 is not None
    ):
        raise ValueError("Pick scorer options cannot be combined with CAG/PSG")
    required = dict(
        method_protocol="pi05_cf_v1",
        model_type="pi05",
        model_backend="jax",
        training_config="pi05_libero",
        state_input_mode="none",
        sampling_num_steps=10,
        guidance_rng="psg_query_noise_v1",
        guidance_scope="full_episode",
    )
    if method == "cag_tf":
        required.update(policy_mode="cag_tf", cag_uncond_empty_prompt=False)
        fields = ("cag_guidance_scale",)
    else:
        required.update(input_modality="vision_language", mask_language_tokens=False, mask_vision_tokens=False)
        fields = ("psg_a", "psg_b")
        if method == "psg_g":
            required.update(psg_a=5.0, psg_b=0.0)
        elif method == "psg_d":
            required.update(psg_a=0.0, psg_b=1.0)
    for name, expected in required.items():
        if server.get(name) != expected or (type(expected) is bool and server.get(name) is not expected):
            raise ValueError(f"Expected {name}={expected!r} from {method} server")
    if type(server.get("seed")) is not int or not 0 <= server["seed"] < 2**32 or not server.get("checkpoint"):
        raise ValueError("Missing or invalid policy seed/checkpoint")
    if any(type(server.get(k)) not in (int, float) or not math.isfinite(server[k]) for k in fields):
        raise ValueError(f"Expected finite {method} weights")
    if method == "cag_tf":
        tag = "cag_tf_w" + str(server["cag_guidance_scale"])
    else:
        tag = f"{method}_a{server['psg_a']}_b{server['psg_b']}"
    # Hash the exact in-memory lists used by the evaluator, preserving condition order.
    catalog = json.dumps({"conditions": conditions, "tasks": tasks}, sort_keys=True, separators=(",", ":"))
    return dict(
        method=method,
        weights={k: server[k] for k in fields},
        tag=tag,
        guidance_scope="full_episode",
        policy_seed=server["seed"],
        renderer=os.environ.get("MUJOCO_GL", "default"),
        catalog_sha256=hashlib.sha256(catalog.encode()).hexdigest(),
    )


def nearest_entity(env, eef_pos):
    """PSG first_close rule for CF tasks, using MuJoCo's post-step world geom centres."""
    entities = set(env.env.objects_dict).union(getattr(env.env, "fixtures_dict", {}))
    model, data = env.sim.model, env.sim.data
    names = sorted(entities, key=len, reverse=True)
    owners = {}
    for i in set(map(int, model.geom_bodyid)):
        body = model.body_id2name(i) or ""
        owners[i] = next((s for s in names if body == s or body.startswith(s + "_")), None)
    distances = np.linalg.norm(np.asarray(data.geom_xpos) - eef_pos, axis=1)
    candidates = [i for i, body in enumerate(model.geom_bodyid) if owners[body] is not None]
    if not candidates or not np.isfinite(distances[candidates]).all():
        raise ValueError("Missing or invalid object geometry at first close")
    nearest = min(candidates, key=distances.__getitem__)
    return owners[model.geom_bodyid[nearest]], float(distances[nearest])


def query_noise(seed, task_id, state_id, query):
    """Match psg/evaluation/rows/_openpi.py without loading PSG's benchmark definitions."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, task_id, state_id, query]))
    return rng.standard_normal((10, 32)).astype(np.float32)


class MethodEpisode:
    """Observe first close and stable pick independently of planning and termination."""

    def __init__(self, spec, initial_state, task_id, state_id, seed):
        self.state_digest = hashlib.sha256(np.asarray(initial_state, dtype="<f8").tobytes()).hexdigest()
        self.target = spec["following_condition"].split()[1]
        self.task_id, self.state_id, self.seed = task_id, state_id, seed
        self.queries = []
        self.pick = None
        self.close_step = self.close_entity = self.distance = None

    def begin(self, env):
        self.env = env
        self.pick = online.FirstPickMetric(env, self.target)

    def request(self, step):
        noise = query_noise(self.seed, self.task_id, self.state_id, len(self.queries))
        self.queries.append(dict(step=step, noise_sha256=hashlib.sha256(noise.tobytes()).hexdigest()))
        return {"noise": noise}

    def after_action(self, step, obs, command):
        if self.close_step is None and command > 0:
            self.close_step = step
            self.close_entity, self.distance = nearest_entity(self.env, obs["robot0_eef_pos"])
        self.pick.observe(step, obs, command)

    def result(self, status):
        valid = status == "valid"
        return dict(
            initial_state_sha256=self.state_digest,
            requested_object=self.target,
            first_close_step=self.close_step,
            first_close_entity=self.close_entity,
            first_close_distance_m=self.distance,
            reach=self.close_entity == self.target if valid else None,
            first_pick=self.pick.outcome if valid else None,
            picked_object=self.pick.picked if self.pick else None,
            first_pick_step=self.pick.step if self.pick else None,
            queries=self.queries,
        )


class GraspMetrics:
    """Count no-close and no-pick as misses, excluding errors and invalid starts."""

    def __init__(self):
        self.counts = {}

    def add(self, task, record):
        counts = self.counts.setdefault(task, Counter())
        if record["reach"] is not None:
            counts["valid"] += 1
            counts["reach"] += int(record["reach"])
            counts[record["first_pick"]] += 1

    @staticmethod
    def rates(counts):
        n = counts["valid"]
        return dict(
            valid=n,
            reach=counts["reach"],
            reach_rate=counts["reach"] / n if n else None,
            first_pick={k: counts[k] for k in ("correct", "wrong", "ambiguous", "no_pick")},
            correct_first_pick_rate=counts["correct"] / n if n else None,
        )

    def summary(self):
        tasks = {k: self.rates(v) for k, v in self.counts.items()}
        valid = [t for t in tasks.values() if t["valid"]]
        macro = {
            key: sum(t[key] for t in valid) / len(valid) if valid else None
            for key in ("reach_rate", "correct_first_pick_rate")
        }
        return dict(tasks=tasks, pooled=self.rates(sum(self.counts.values(), Counter())), macro=macro)
