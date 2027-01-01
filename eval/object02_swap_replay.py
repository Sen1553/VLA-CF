"""Object02: exchange two settled XY positions under identical baseline controls."""

import numpy as np

from eval.object02_fixed_replay import capture


_SWAP = ("butter_1", "tomato_sauce_1")


def _xy_indices(base):
    indices = []
    for name in _SWAP:
        joint = base.objects_dict[name].joints[-1]
        addr = base.sim.model.get_joint_qpos_addr(joint)
        if not isinstance(addr, (tuple, list, np.ndarray)) or len(addr) != 2 or addr[1] - addr[0] != 7:
            raise ValueError("Expected an independent free joint for " + name)
        indices.append([addr[0], addr[0] + 1])
    if len(set(indices[0] + indices[1])) != 4:
        raise ValueError("Object joints overlap")
    return np.asarray(indices)


def _swapped(initial, indices, settled_xy):
    """Place each body at the other's post-warmup site, retaining its own settling offset."""
    settled_xy = np.asarray(settled_xy, dtype=float)
    if settled_xy.shape != (2, 2) or not np.isfinite(settled_xy).all():
        raise ValueError("Expected two finite baseline XY positions after warmup")
    # The initial state stores free-joint positions, while the experiment
    # compares settled body centres. Their offsets need not be identical.
    offset = settled_xy - initial[indices]
    result = initial.copy()
    result[indices] = settled_xy[::-1] - offset
    return result


def _contact(base):
    """Exclude contact of either moved body with another movable body, including the arm."""
    model, data = base.sim.model, base.sim.data
    moved = {base.obj_body_id[k] for k in _SWAP}
    for i in range(data.ncon):
        contact = data.contact[i]
        a, b = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
        if (a in moved or b in moved) and a != b and model.body_weldid[a] and model.body_weldid[b]:
            return True
    return False


def _reset_swapped(scene, spec, traj, settled_xy):
    env = scene.sim
    env.seed(scene.seed)
    env.reset()
    initial = np.array(scene.states[traj["episode_index"]], dtype=float, copy=True)
    # LIBERO free-joint addresses refer to qpos. A flattened MjSim state starts
    # with time followed by qpos, qvel and (if present) actuator state.
    indices = _xy_indices(env.env)
    qsize = len(env.sim.data.qpos)
    if initial.ndim != 1 or initial.size < 1 + qsize or not np.isfinite(initial).all():
        raise ValueError("Malformed flattened initial state")
    expected = _swapped(initial, 1 + indices, settled_xy)
    env.set_init_state(expected.copy())
    if (not np.allclose(env.get_sim_state(), expected, rtol=0, atol=1e-12)
            or not np.allclose(env.sim.data.qpos, expected[1:1+qsize], rtol=0, atol=1e-12)):
        raise ValueError("Swapped initial state differs from expected free-joint exchange")
    # This is a physical layout change. Both cameras are sampled normally by
    # LIBERO, using exactly the same warmup and action schedule as the baseline.
    for _ in range(10):
        obs, _, done, _ = env.step(scene.main.LIBERO_DUMMY_ACTION)
        if done:
            return None, "swap_terminated_during_warmup"
        if _contact(env.env):
            return None, "swap_contact_during_warmup"
    conditions = spec["spec"]["conditions"]
    baseline = env.evaluate_conditions(conditions)
    if set(baseline) != set(conditions):
        raise ValueError("Incomplete swapped initial condition evaluation")
    if any(baseline.values()):
        return None, "swap_invalid_initial"
    return obs, None


def _compare(frame, original, indices, exchange, atol):
    if not np.allclose(frame["obs/ee_pos"], original["start_eef"], rtol=0, atol=atol):
        return "swap_start_eef"
    if not np.allclose(frame["state"], original["state"], rtol=0, atol=atol):
        return "swap_proprio"
    expected = original["goals"].copy()
    expected[exchange, :2] = expected[exchange[::-1], :2]
    actual = frame["label_evidence/object_positions"][indices]
    if not np.allclose(actual, expected, rtol=0, atol=atol):
        print(f"swap_layout_drift: actual minus expected XYZ (mm) in candidate order "
              f"{np.round(1000 * (actual - expected), 6).tolist()} tolerance={1000 * atol:g} mm")
        return "swap_layout_drift"
    for key in ("image", "wrist_image"):
        if frame[key].shape != original[key].shape or frame[key].dtype != np.uint8:
            raise ValueError("Invalid swapped camera frame: " + key)
    if np.array_equal(frame["image"], original["image"]):
        raise ValueError("Object exchange left main camera unchanged")
    return None


def capture_swap(scene, spec, traj, starts, object_ids, atol):
    """One dict per start. Reject branches with different motion, contact or layout."""
    from eval.collect_pick_data import Args, SimulatorReader

    starts, object_ids = list(starts), list(object_ids)
    if not starts:
        return []
    if len(object_ids) != 3 or set(object_ids) != {*_SWAP, "cream_cheese_1"}:
        raise ValueError("Expected Object02 candidates")
    # capture verifies all recorded actions, the reset identity, the raw
    # observation hash and the stepwise original EEF history.
    # Even if the caller only scores later windows, calibrate at step zero
    # before any policy action can move an object. Never score an extra window.
    query_starts = starts if starts[0] == 0 else [0] + starts
    originals = capture(scene, spec, traj, query_starts, object_ids, atol)
    exchange = [object_ids.index(name) for name in _SWAP]
    settled_xy = originals[0]["goals"][exchange, :2]
    if starts[0] != 0:
        originals = originals[1:]
    env = scene.sim
    obs, reason = _reset_swapped(scene, spec, traj, settled_xy)
    if reason:
        return [dict(skip_reason=reason) for _ in starts]
    reader = SimulatorReader(env, Args(resize_size=224), scene.main.image_tools, scene.main._quat2axisangle)
    indices = [reader.object_names.index(name) for name in object_ids]
    rows, t = [], 0
    for start, original in zip(starts, originals):
        while t < start + 5:
            if t == start:
                frame = reader.read(obs)
                skip = _compare(frame, original, indices, exchange, atol)
            step = traj["steps"][t]
            obs, _, done, _ = env.step(list(step["action"]))
            eef = np.asarray(obs["robot0_eef_pos"], float)
            if eef.shape != (3,) or not np.isfinite(eef).all():
                raise ValueError("Invalid counterfactual EEF")
            if done:
                reason = "swap_terminated"
            elif _contact(env.env):
                reason = "swap_contact"
            elif not np.allclose(eef, step["eef_pos"], rtol=0, atol=atol):
                reason = "swap_eef_divergence"
            if reason:
                # Even a later apparent recovery would have a different history.
                rows.extend(dict(skip_reason=reason) for _ in range(len(starts) - len(rows)))
                return rows
            t += 1
        if skip:
            rows.append(dict(skip_reason=skip))
            continue
        rows.append(dict(original_image=original["image"], original_wrist_image=original["wrist_image"],
                         image=frame["image"], wrist_image=frame["wrist_image"], state=frame["state"],
                         actions=original["actions"], start_eef=frame["obs/ee_pos"],
                         goals=frame["label_evidence/object_positions"][indices], endpoint=eef.copy()))
    return rows
