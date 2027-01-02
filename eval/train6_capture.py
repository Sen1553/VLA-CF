"""Recover Train6 query inputs and replay local counterfactual action chunks.

Use the LIBERO environment and object02_fixed_replay.open_scene. All steps are
zero-based query offsets or, equivalently, counts of actions already executed.
Geometry is kept separate from the inputs to the policy.
"""

import numpy as np

from eval.collect_pick_data import Args, SimulatorReader, guidance_query_key
from eval.online_pick_guidance import OnlineEpisode
from eval.summarize_online_guidance import check_first_close


def query_steps(traj, starts):
    """Include the query which produced the first close, even for a partial chunk."""
    log, steps = traj["pick_guidance"], traj["steps"]
    check_first_close(log, steps)
    stop = log["stop_step"]
    end = len(steps) if stop is None else stop + 1
    available = list(range(0, end, 5))
    if not available or [q["step"] for q in log["queries"] if q["step"] < end] != available:
        raise ValueError("Missing pre-close policy query")
    if starts is None:
        return available
    if any(type(t) is not int or t < 0 or t % 5 for t in starts):
        raise ValueError("Use nonnegative multiples of five for query offsets")
    return [t for t in available if t in starts or t == available[-1]]


def _reset(scene, spec, traj, object_ids, atol):
    log = traj["pick_guidance"]
    init = log["init_state_id"]
    if (scene.task_key != spec["task_key"] or log["arm"] not in ("baseline", "guided")
            or log["status"] != "valid" or log["guidance_stop"] != "first_close"
            or type(init) is not int or not 0 <= init < len(scene.states) or traj["episode_index"] != init
            or traj["sent_prompt"] != spec["prompt"] or log["requested_object"] != spec["target"]
            or len(set(object_ids)) != len(object_ids) or spec["target"] not in object_ids
            or not np.isfinite(atol) or atol < 0):
        raise ValueError("Expected a valid first-close episode, matching task/target and nonnegative tolerance")
    state = scene.states[init]
    audit = OnlineEpisode(log["arm"], spec["spec"], state, spec["scene"], guidance_stop="first_close")
    if audit.group != log["split_group_id"]:
        raise ValueError(f"Initial state {init} does not match split_group_id")
    env = scene.sim
    env.seed(scene.seed)
    env.reset()
    env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step(scene.main.LIBERO_DUMMY_ACTION)
    conditions = spec["spec"]["conditions"]
    initial = env.evaluate_conditions(conditions)
    if set(initial) != set(conditions) or any(initial.values()):
        raise ValueError(f"Unexpected initial conditions for state {init}")
    audit.begin(env, obs)
    if not audit.initial_observation_sha256 or audit.initial_observation_sha256 != log["initial_observation_sha256"]:
        raise ValueError(f"Initial state {init} does not match initial_observation_sha256")
    reader = SimulatorReader(env, Args(resize_size=224), scene.main.image_tools, scene.main._quat2axisangle)
    return obs, reader, [reader.object_names.index(name) for name in object_ids]


def _advance(scene, steps, t, atol):
    """Verify the whole replay prefix, including observations between queries."""
    record = steps[t]
    action = np.asarray(record["action"], dtype=float)
    if record["timestep"] != t + 10 or action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError(f"Bad timestep or recorded command at step {t}")
    obs, _, done, _ = scene.sim.step(action.tolist())
    if done and t + 1 < len(steps):
        raise ValueError(f"Replay terminated early after action {t}")
    for key, size in (("eef_pos", 3), ("eef_quat", 4), ("gripper_qpos", 2)):
        expected = np.asarray(record[key], dtype=float)
        actual = np.asarray(obs["robot0_" + key], dtype=float)
        if (expected.shape != (size,) or actual.shape != expected.shape or not np.isfinite(actual).all()
                or not np.allclose(actual, expected, rtol=0, atol=atol)):
            raise ValueError(f"Replay {key} mismatch after action {t}")
    return obs


def _point(step, obs, reader, indices):
    """Distances use current object positions. Query 'goals' stay frozen separately."""
    goals = reader.positions()[indices]
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    if (eef.shape != (3,) or goals.shape != (len(indices), 3)
            or not np.isfinite(eef).all() or not np.isfinite(goals).all()):
        raise ValueError(f"Invalid positions after {step} actions")
    delta = 1000 * (eef - goals)
    return dict(step=step, eef=eef.tolist(), goals=goals.tolist(),
                xy_mm=np.linalg.norm(delta[:, :2], axis=1).tolist(),
                xyz_mm=np.linalg.norm(delta, axis=1).tolist())


def capture(scene, spec, traj, starts, object_ids, atol):
    """Replay through the first close. Only actions[:executed_steps] were executed.

    A query's endpoint is after its executed prefix, including a closing action
    when present. Padding the unused suffix only enables a fixed-shape cache.
    The policy's full chunk must be regenerated for action-gradient diagnostics.
    """
    selected = set(query_steps(traj, starts))
    log, steps = traj["pick_guidance"], traj["steps"]
    queries = {q["step"]: q for q in log["queries"]}
    stop = log["stop_step"]
    end = len(steps) if stop is None else stop + 1
    obs, reader, indices = _reset(scene, spec, traj, object_ids, atol)
    trace = [_point(0, obs, reader, indices)]
    windows = []
    for start in range(0, end, 5):
        q = queries[start]
        if q["guidance_query_key"] != guidance_query_key(log["split_group_id"], 0, start):
            raise ValueError(f"Noise key mismatch at step {start}")
        if start in selected:
            frame = reader.read(obs)
            for key in ("image", "wrist_image"):
                if frame[key].shape != (224, 224, 3) or frame[key].dtype != np.uint8:
                    raise ValueError(f"Unexpected {key} at step {start}")
        count = min(5, end - start)
        for t in range(start, start + count):
            obs = _advance(scene, steps, t, atol)
            trace.append(_point(t + 1, obs, reader, indices))
        if start in selected:
            actions = np.zeros((5, 7), dtype=float)
            actions[:count] = [row["action"] for row in steps[start:start + count]]
            windows.append(dict(step=start, guidance_query_key=q["guidance_query_key"],
                                guidance_enabled=q["guidance_enabled"], executed_steps=count,
                                image=frame["image"], wrist_image=frame["wrist_image"], state=frame["state"],
                                actions=actions, start_eef=frame["obs/ee_pos"],
                                goals=frame["label_evidence/object_positions"][indices],
                                endpoint=np.asarray(trace[-1]["eef"])))
    return dict(windows=windows, trace=trace, close=None if stop is None else trace[-1])


def replay_commands(scene, spec, traj, step, object_ids, atol, commands, *, full_base=False):
    """Return per-branch traces beginning at the same pre-query state.

    Reset and replay the logged prefix for each branch so the controller's
    internal history is reconstructed too. Stop on the first close or terminal
    transition. With full_base, retain a separate unguided lookahead for the
    Oracle reference. Only this lookahead continues through a closing action.
    """
    if type(step) is not int or step not in query_steps(traj, None) or not commands:
        raise ValueError("Expected a pre-close query and at least one branch")
    traces = {}
    reference = None
    for name, chunk in commands.items():
        actions = np.asarray(chunk, dtype=float)
        if actions.shape != (5, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Expected five finite 7D commands in {name}")
        obs, reader, indices = _reset(scene, spec, traj, object_ids, atol)
        for t in range(step):
            obs = _advance(scene, traj["steps"], t, atol)
        state = np.asarray(scene.sim.get_sim_state(), dtype=float)
        if not np.isfinite(state).all():
            raise ValueError("Nonfinite simulator state")
        if reference is None:
            reference = state.copy()
        elif state.shape != reference.shape or not np.allclose(state, reference, rtol=0, atol=atol):
            raise ValueError(f"Branch {name} does not share initial state at step {step}")
        trace = [_point(step, obs, reader, indices)]
        lookahead = full_base and name == "base"
        first_close = None
        for t, action in enumerate(actions, start=step):
            obs, _, done, _ = scene.sim.step(action.tolist())
            trace.append(_point(t + 1, obs, reader, indices))
            if first_close is None and action[6] > 0:
                first_close = len(trace)
            if done or (first_close is not None and not lookahead):
                break
        if lookahead:
            traces["base_lookahead"] = trace
        traces[name] = trace[:first_close]
    return traces
