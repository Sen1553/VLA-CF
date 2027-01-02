"""Privileged geometric reference for three Train6 diagnostics, never dev/test."""

from types import SimpleNamespace

import numpy as np

from eval import cf19_online as cf, cf19_train_probe as probe
from eval.train6_oracle_shadow import Shadow


PROTOCOL = "train6_shadow_xy_v1"
TASKS = ("spatial05", "ood11", "spatial02")
STRENGTHS = (3, 5, 7)


def direction(matrix, target, endpoint):
    """J is mm per raw XY command. A common metres-to-mm factor cancels."""
    J, goal, end = [np.asarray(x, dtype=float) for x in (matrix, target, endpoint)]
    if (J.shape != (2, 10) or goal.shape != (2,) or end.shape != (2,)
            or not all(np.isfinite(x).all() for x in (J, goal, end))):
        raise ValueError("Expected a finite 2x10 Jacobian and world-frame XY coordinates")
    grad = (J.T @ (goal - end)).reshape(5, 2)
    norm = np.linalg.norm(grad)
    if not np.isfinite(norm):
        raise ValueError("Invalid Oracle norm")
    return (grad / norm if norm > 1e-10 else np.zeros_like(grad)).astype(np.float32)


def check_metadata(plan, server):
    expected = dict(guidance="oracle_xy", oracle_protocol=PROTOCOL, guidance_axes="xy",
                    oracle_jacobian_sha256=plan["jacobian_sha"], oracle_pi_sha256=plan["pi_sha"],
                    oracle_model_source_sha256=plan["model_source"], scorer_sha256=None,
                    seed=7, training_config="pi05_libero", guidance_normalization="unit",
                    guidance_max_time=.5, sampling_num_steps=10, guidance_rng="per_query_v1")
    bad = [k for k, v in expected.items() if k not in server or server[k] != v]
    if bad or plan["schema"] != PROTOCOL or server["guidance_strength"] not in STRENGTHS:
        raise ValueError(f"Wrong Train6 Oracle server or calibration. Check {bad}")


def check_first(actions, reference):
    prior = np.asarray(reference, dtype=float)
    if (prior.shape != (5, 7) or not np.isfinite(prior).all() or actions.shape != prior.shape
            or not np.allclose(actions, prior, rtol=0, atol=1e-5)
            or not np.array_equal(actions[:, 6] > 0, prior[:, 6] > 0)):
        raise ValueError("First unguided chunk differs from Train6 baseline. Check policy, RNG and inputs.")


class Oracle:
    def __init__(self, main, args, server):
        from eval.object02_gradients import _check_scene
        self.plan = cf.read_json(args.oracle_plan)
        check_metadata(self.plan, server)
        catalog = cf.catalog()
        tasks = [k for k in TASKS if catalog[k]["suite"] == args.task_suite_name
                 and catalog[k]["tid"] == args.starting_task_id and catalog[k]["role"] == "pick_pool"]
        if (len(tasks) != 1 or self.plan["tasks"][tasks[0]] != catalog[tasks[0]]
                or args.num_tasks != 1 or args.num_trials_per_task != probe.COUNT
                or args.init_state_start != probe.STARTS[tasks[0]] or args.seed != 7
                or args.host != "127.0.0.1" or args.guidance_stop != "first_close"
                or args.guidance_max_steps or args.guidance_arm != "guided"
                or not args.low_load or not (args.model_name or "").startswith("cf19_oracle_")):
            raise ValueError("Oracle restricted to paired Train6 diagnostic batches")
        self.task = tasks[0]
        self.main, self.args, self.shadow = main, args, None
        self.calibration = _check_scene(self.plan)

    def prepare(self, client, request, experiment, env, obs, task, conditions, state, init, history):
        """One logged query, two policy calls with the same folded key. No live step here."""
        from eval.object02_gradients import _check_controller
        spec = self.plan["tasks"][self.task]
        ref = self.plan["reference"][self.task][str(init)]
        q = experiment.queries[-1]
        if (q["step"] != len(history) or q["guidance_query_key"] != request["guidance_query_key"]
                or not q["guidance_enabled"] or not request["guidance_enabled"]
                or spec["target"] != experiment.target or spec["prompt"] != request["prompt"]
                or ref["group"] != experiment.group or ref["observation"] != experiment.initial_observation_sha256):
            raise ValueError(f"Unpaired Oracle state {self.task} init={init} step={len(history)}")
        if self.shadow is None:
            _check_controller(SimpleNamespace(sim=env, task_key=spec["task_key"]), self.calibration)
            self.shadow = Shadow(self.main, task, self.args, conditions)
        base = np.asarray(client.infer(dict(request, guidance_enabled=False))["actions"], dtype=float)
        if base.shape != (10, 7) or not np.isfinite(base).all():
            raise ValueError("Invalid Oracle unguided actions")
        if not history:
            check_first(base[:5], ref["first_actions"])
        evidence = experiment.metric.evidence
        target = evidence.positions()[evidence.object_names.index(experiment.target), :2].copy()
        end = self.shadow.endpoint(state, [r["action"] for r in history], obs, env, base[:5])
        raw = direction(self.plan["matrix"], target, end)
        request["oracle_raw_xy"] = raw
        q["oracle"] = dict(target_xy=target.tolist(), base_end_xy=end.tolist(), raw_xy=raw.tolist(),
                           base_actions=base[:5].tolist(), start_xy=np.asarray(obs["robot0_eef_pos"])[:2].tolist())

    def close(self):
        if self.shadow is not None:
            self.shadow.close()
            self.shadow = None
