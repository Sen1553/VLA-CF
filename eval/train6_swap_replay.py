"""Paired original / physically moved train6 baseline, at fixed recorded controls."""

import numpy as np

from eval import layout_replay as layout
from eval.online_pick_guidance import OnlineEpisode
from eval.replay_pick_guidance import ReplayMismatch


def _reset(scene, spec, traj, groups, moves, supports, reference):
    env, init = scene.sim, traj["episode_index"]
    log, state = traj["pick_guidance"], np.asarray(scene.states[init], dtype=float)
    audit = OnlineEpisode("baseline", spec["spec"], state, spec["scene"], guidance_stop="first_close")
    if (scene.task_key != spec["task_key"] or log["arm"] != "baseline" or log["status"] != "valid"
            or log["init_state_id"] != init or audit.group != log["split_group_id"]):
        raise ValueError("Wrong baseline, scene or initial state")
    env.seed(scene.seed)
    env.reset()
    initial = layout._translate(env, state, moves)
    env.set_init_state(initial.copy())
    if not np.array_equal(initial, env.get_sim_state()):
        raise ValueError("Incomplete replay reset")
    owners = layout._geom_owners(env)
    warmup = []
    for t in range(10):
        warmup.append(layout._contacts(env, owners, groups, supports, step=t, warmup=True,
                                      reference=None if reference is None else reference[t]))
        obs, _, done, _ = env.step(scene.main.LIBERO_DUMMY_ACTION)
        if done:
            raise ReplayMismatch("warmup_terminated")
    conditions = spec["spec"]["conditions"]
    flags = env.evaluate_conditions(conditions)
    if set(flags) != set(conditions) or any(flags.values()):
        raise ReplayMismatch("invalid_initial")
    if not moves:
        audit.begin(env, obs)
        if not audit.initial_observation_sha256 or audit.initial_observation_sha256 != log["initial_observation_sha256"]:
            raise ValueError("Original reset image or robot state changed")
    return obs, owners, warmup


def capture(scene, spec, traj, starts, ids, atol, *, groups, layout_atol, min_pixels):
    """Replay twice, retaining complete paired windows before any disturbed history.

    The first two IDs are the exposed targets. Spatial05 moves the cookie box
    together with its bowl. All translations use the settled support planes.
    """
    if not starts:
        return []
    env = scene.sim
    steps = traj["steps"][:starts[-1] + 5]
    actions = np.asarray([s["action"] for s in steps], float)
    expected = np.asarray([s["eef_pos"] for s in steps], float)
    if (len(steps) != starts[-1] + 5 or actions.shape != (len(steps), 7)
            or expected.shape != (len(steps), 3) or not np.isfinite(actions).all()
            or not np.isfinite(expected).all() or any(s["timestep"] != i + 10 for i, s in enumerate(steps))):
        raise ValueError("Corrupt baseline history")
    moved = [name for stack in groups for name in stack]
    if (len(groups) != 2 or len(moved) != len(set(moved))
            or [stack[-1] for stack in groups] != ids[:2]):
        raise ValueError("Expected two disjoint stacks, top objects in prompt order")
    original, pairs, omitted = {}, {}, {}
    moves, supports, reference = {}, None, None
    controls = np.empty((len(steps) + 1, 3))
    for branch in ("original", "swap"):
        swapped = branch == "swap"
        if swapped and not original:
            break
        end = (max(original) if swapped else starts[-1]) + 5
        try:
            obs, owners, warmup = _reset(scene, spec, traj, groups, moves, supports, reference)
            reader = layout._reader(env, dict(resize_size=224))
            bodies = [env.env.obj_body_id[obj] for obj in ids]
            stack_ids = [ids.index(name) for name in moved]
            offsets = np.array([moves.get(k, np.zeros(3)) for k in ids])
            for t in range(end + 1):
                if t:
                    obs, _, done, _ = env.step(actions[t-1].tolist())
                    if done:
                        raise ReplayMismatch("terminated")
                xyz = env.sim.data.body_xpos[bodies]
                quats = env.sim.data.body_xquat[bodies][stack_ids]
                eef = np.asarray(obs["robot0_eef_pos"], float)
                if eef.shape != (3,) or not all(np.isfinite(v).all() for v in (env.get_sim_state(), xyz, quats, eef)):
                    raise ValueError("Invalid simulator state")
                if not swapped:
                    controls[t] = eef
                    if t and not np.allclose(eef, expected[t-1], rtol=0, atol=atol):
                        raise ValueError(f"Original EEF diverged after action {t-1}")
                elif not np.allclose(eef, controls[t], rtol=0, atol=atol):
                    raise ReplayMismatch("eef_divergence")
                observed = layout._contacts(env, owners, groups, supports, step=t)
                if not t and not swapped:
                    settled, rotation, supports = xyz.copy(), quats.copy(), observed
                error = np.linalg.norm(xyz - settled - offsets, axis=1)
                dots = np.abs(np.sum(quats * rotation, axis=1))
                if error[stack_ids].max() > layout_atol or dots.min() < np.cos(np.deg2rad(5) / 2):
                    raise ReplayMismatch("unstable_layout")
                if t - 5 in starts and t - 5 not in omitted:
                    row["endpoint"] = eef.copy()
                    if swapped:
                        first = original[t - 5]
                        pairs[t - 5] = {k: np.stack([first[k], row[k]]) for k in first}
                    else:
                        original[t - 5] = row
                if t not in starts or t in omitted or t == end:
                    continue
                try:
                    layout._visibility(env, owners, ids[:2], scene.main.LIBERO_ENV_RESOLUTION, min_pixels)
                except ReplayMismatch as exc:
                    omitted[t] = branch + "_" + str(exc)
                    continue
                frame = reader.read(obs)
                if swapped:
                    first = original[t]
                    if not np.allclose(frame["state"], first["state"], rtol=0, atol=atol):
                        raise ReplayMismatch("proprio_divergence")
                    if np.array_equal(frame["image"], first["image"]):
                        raise ReplayMismatch("unchanged_image")
                    if np.max(np.linalg.norm(xyz - first["goals"] - offsets, axis=1)) > layout_atol:
                        raise ReplayMismatch("layout_mismatch")
                    if np.min(np.linalg.norm(xyz[:2, :2] - first["goals"][:2, :2], axis=1)) < .03:
                        raise ReplayMismatch("insufficient_target_displacement")
                row = dict(image=frame["image"], wrist_image=frame["wrist_image"], state=frame["state"],
                           actions=actions[t:t+5].copy(), goals=xyz.copy(), start_eef=eef.copy())
        except ReplayMismatch as exc:
            complete = pairs if swapped else original
            for t in starts:
                if t not in complete:
                    omitted.setdefault(t, branch + "_" + str(exc))
        if not swapped and original:
            reference = warmup
            moves, supports = layout._exchange(groups, dict(zip(ids, settled)), supports)
    return [dict(skip_reason=omitted[t]) if t in omitted else pairs[t] for t in starts]
