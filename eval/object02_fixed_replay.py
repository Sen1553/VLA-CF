"""Reconstruct fixed policy inputs from verified Object02 baseline episodes."""

from contextlib import contextmanager
from typing import NamedTuple

import numpy as np


class _Scene(NamedTuple):
    sim: object
    states: object
    task_key: str
    seed: int
    main: object


@contextmanager
def open_scene(spec, seed=7):
    """Reuse the online evaluator's renderer across episodes of the same task."""
    from eval import main_cf as main

    np.random.seed(seed)
    suite = main.benchmark.get_benchmark_dict()[spec["suite"]]()
    task = suite.get_task(spec["tid"])
    key = task.problem_folder + "/" + task.bddl_file
    if key != spec["task_key"] or task.language != spec["prompt"]:
        raise ValueError("LIBERO task or prompt differs from the baseline")
    states = suite.get_task_init_states(spec["tid"])
    sim, _ = main._get_libero_env(task, main.LIBERO_ENV_RESOLUTION, seed)
    try:
        sim.set_success_any_conditions(spec["spec"]["conditions"])
        yield _Scene(sim, states, key, seed, main)
    finally:
        sim.close()


def _reset(env, spec, traj):
    from eval.online_pick_guidance import OnlineEpisode

    log = traj["pick_guidance"]
    init = log["init_state_id"]
    if (env.task_key != spec["task_key"] or log["arm"] != "baseline" or log["status"] != "valid"
            or type(init) is not int or not 0 <= init < len(env.states) or init != traj["episode_index"]):
        raise ValueError("Expected a valid baseline episode for this scene and initial state")
    state = env.states[init]
    audit = OnlineEpisode("baseline", spec["spec"], state, spec["scene"], guidance_stop="first_close")
    if audit.group != log["split_group_id"]:
        raise ValueError(f"Initial state {init} does not match split_group_id")

    sim = env.sim
    sim.seed(env.seed)
    sim.reset()
    sim.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = sim.step(env.main.LIBERO_DUMMY_ACTION)
    conditions = spec["spec"]["conditions"]
    baseline = sim.evaluate_conditions(conditions)
    if set(baseline) != set(conditions) or any(baseline.values()):
        raise ValueError(f"Unexpected initial conditions for state {init}")
    # OnlineEpisode hashes the raw observations before rotation or resizing.
    audit.begin(sim, obs)
    if not audit.initial_observation_sha256 or audit.initial_observation_sha256 != log["initial_observation_sha256"]:
        raise ValueError(f"State {init} does not match initial_observation_sha256")
    return obs


def capture(env, spec, traj, starts, object_ids, atol):
    """Replay once through the last requested window. All positions are world XYZ in metres."""
    from eval.collect_pick_data import Args, SimulatorReader

    starts = list(starts)
    if not starts:
        return []
    steps = traj["steps"]
    if (not np.isfinite(atol) or atol < 0 or len(object_ids) != 3 or len(set(object_ids)) != 3
            or starts != sorted(set(starts)) or any(not isinstance(t, (int, np.integer)) or t < 0 or t % 5
                                                     or t + 5 > len(steps) for t in starts)):
        raise ValueError("Expected nonnegative atol, three objects and ordered complete five-step windows")
    prefix = steps[:starts[-1] + 5]
    actions = np.asarray([step["action"] for step in prefix], dtype=float)
    expected = np.asarray([step["eef_pos"] for step in prefix], dtype=float)
    if (actions.shape != (len(prefix), 7) or expected.shape != (len(prefix), 3)
            or not np.isfinite(actions).all() or not np.isfinite(expected).all()
            or any(step["timestep"] != t + 10 for t, step in enumerate(prefix))):
        raise ValueError("Invalid action, EEF position or timestep in baseline history")

    obs = _reset(env, spec, traj)
    reader = SimulatorReader(env.sim, Args(resize_size=224), env.main.image_tools, env.main._quat2axisangle)
    indices = [reader.object_names.index(name) for name in object_ids]
    requested = set(starts)
    rows = []
    for start in range(0, len(prefix), 5):
        if start in requested:
            frame = reader.read(obs)
            for key in ("image", "wrist_image"):
                if frame[key].shape != (224, 224, 3) or frame[key].dtype != np.uint8:
                    raise ValueError(f"Unexpected {key} format at step {start}")
        for t in range(start, start + 5):
            obs, _, done, _ = env.sim.step(actions[t].tolist())
            eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
            if eef.shape != (3,) or not np.allclose(eef, expected[t], rtol=0, atol=atol):
                raise ValueError(f"State {traj['episode_index']} EEF mismatch after action {t}")
            if done and t + 1 < len(steps):
                raise ValueError(f"Replay terminated early after action {t}")
        if start in requested:
            # Freeze object centres at query time, even if contact moves them during the window.
            rows.append(dict(image=frame["image"], wrist_image=frame["wrist_image"], state=frame["state"],
                             actions=actions[start:start + 5].copy(), start_eef=frame["obs/ee_pos"],
                             goals=frame["label_evidence/object_positions"][indices], endpoint=eef.copy()))
    return rows
