"""Paired CF19 replay from an HDF5 reset, with two physical sites exchanged.

The caller owns the offscreen environment (replay_pick_guidance._make_env).
Only the initial free-joint translations change. The controller is reset and
receives the recorded warmup, history and full five-action query in both runs.
Contact and stability checks sample every control boundary.
"""

import json

import numpy as np

from eval.collect_pick_data import Args, DUMMY_ACTION, SimulatorReader, _controller_config_json
from eval.replay_pick_guidance import ReplayMismatch, _recording

CONTACT_POLICY = "paired_support_warmup_v2"
_PENETRATION_M = .003


def _reader(env, config):
    # Keep renderer, policy and LIBERO imports out of offline planning and tests.
    from eval import main_cf as main

    return SimulatorReader(env, Args(resize_size=config["resize_size"]), main.image_tools, main._quat2axisangle)


def _translate(env, initial, shifts):
    """Addresses are relative to qpos, after time in a flattened MjSimState."""
    nq = len(env.sim.data.qpos)
    if initial.ndim != 1 or initial.size < 1 + nq:
        raise ValueError("Invalid flattened initial state")
    result, used = initial.copy(), set()
    for name, delta in shifts.items():
        joints = env.env.objects_dict[name].joints
        addr = env.sim.model.get_joint_qpos_addr(joints[-1]) if joints else None
        if (not isinstance(addr, (tuple, list, np.ndarray)) or len(addr) != 2
                or addr[1] - addr[0] != 7 or not 0 <= addr[0] < addr[1] <= nq
                or used.intersection(range(*addr))):
            raise ReplayMismatch("invalid_free_joint")
        used.update(range(*addr))
        result[1 + addr[0]:4 + addr[0]] += delta
    return result


def _geom_owners(env):
    # A rigid object can include several welded sub-bodies and visual meshes.
    model = env.sim.model
    by_id = {env.env.obj_body_id[name]: name for name in env.env.objects_dict}
    welded = np.asarray(model.body_weldid)[model.geom_bodyid]
    return {i: by_id[body] for i, body in enumerate(welded) if body in by_id}


def _contacts(env, owners, groups, expected, *, step, warmup=False, reference=None):
    """Check contacts, pairing only transient warmup support depths across resets."""
    model, data = env.sim.model, env.sim.data
    sites = {stack[0]: [] for stack in groups}
    moved = {name for stack in groups for name in stack}
    links = {(lower, upper) for stack in groups for lower, upper in zip(stack, stack[1:])}
    touching = set()
    depths = {}
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = owners.get(c.geom1), owners.get(c.geom2)
        if a == b:
            continue
        if a not in moved and b not in moved:
            # Existing stacks elsewhere may touch. Contact of any movable
            # with the robot (or an articulated fixture) excludes the query.
            if not (a and b):
                other = c.geom2 if a else c.geom1
                if model.body_weldid[model.geom_bodyid[other]] != 0:
                    raise ReplayMismatch("unexpected_contact")
            continue
        def reject(reason, limit=None):
            error = ReplayMismatch(reason)
            error.detail = dict(stage="warmup" if warmup else "policy", step=step,
                                bodies=[a or "static/robot", b or "static/robot"],
                                geoms=[int(c.geom1), int(c.geom2)],
                                distance_mm=float(c.dist * 1000) if np.isfinite(c.dist) else None,
                                limit_mm=None if limit is None else limit * 1000)
            raise error

        if not np.isfinite(c.dist):
            reject("penetration")
        if a and b:
            if c.dist < -_PENETRATION_M:
                reject("penetration", _PENETRATION_M)
            if (a, b) in links:
                link, nz = (a, b), c.frame[2]
            elif (b, a) in links:
                link, nz = (b, a), -c.frame[2]
            else:
                reject("unexpected_contact")
            # A bowl may also touch a side wall. Require at least one
            # contact with an upward component from the lower object.
            if c.dist <= .001 and nz > 0:
                touching.add(link)
            continue
        name, other = (a, c.geom2) if a else (b, c.geom1)
        if name not in sites or model.body_weldid[model.geom_bodyid[other]] != 0:
            reject("unexpected_contact")
        # MuJoCo normal points from geom1 to geom2. The contact position is
        # halfway between the surfaces, so remove half the signed separation.
        nz = float(c.frame[2]) * (-1 if a else 1)
        z = float(c.pos[2]) - nz * c.dist / 2
        if not np.isfinite([nz, z]).all() or nz < .95:
            reject("nonhorizontal_support")
        # LIBERO resets can start with a body inside its support. Collection
        # steps through this transient before recording observation zero.
        # Only allow a swapped transient already seen for this very body at
        # this warmup step. No relaxation for stacks, robots or policy steps.
        depth = max(0., -float(c.dist))
        if warmup:
            depths[name] = max(depths.get(name, 0.), depth)
        limit = _PENETRATION_M
        if warmup and reference is not None:
            limit = max(limit, reference.get(name, 0.) + 1e-5)
        if depth > limit and (not warmup or reference is not None):
            reject("penetration", limit)
        if expected is not None:
            geoms, height = expected[name]
            if other not in geoms or abs(z - height) > .003:
                reject("wrong_support")
        if c.dist <= .001:
            sites[name].append((int(other), z))
    if warmup:
        return depths
    if touching != links:
        raise ReplayMismatch("stack_contact_lost")
    supports = {}
    for name, points in sites.items():
        if not points:
            raise ReplayMismatch("missing_support")
        geoms, heights = zip(*points)
        if np.ptp(heights) > .003:
            raise ReplayMismatch("ambiguous_support")
        supports[name] = set(geoms), float(np.median(heights))
    return supports


def _exchange(groups, settled, supports):
    """Translate each stack as a unit using the measured support-plane heights."""
    first, second = (stack[0] for stack in groups)
    dz = supports[second][1] - supports[first][1]
    if supports[first][0].intersection(supports[second][0]) and abs(dz) < .003:
        dz = 0.  # Preserve the exact z on the same tabletop.
    delta = settled[second] - settled[first]
    delta[2] = dz
    shifts = {name: direction * delta for direction, stack in zip((1, -1), groups) for name in stack}
    return shifts, {first: supports[second], second: supports[first]}


def _visibility(env, owners, targets, size, minimum):
    # robosuite 1.4.1 returns [MuJoCo object type, object id] per pixel.
    # Restrict to mjOBJ_GEOM (5), excluding sites with overlapping numeric ids.
    try:
        mask = np.asarray(env.sim.render(width=size, height=size, camera_name="agentview", segmentation=True))
    except (TypeError, NotImplementedError) as exc:
        raise ReplayMismatch("segmentation_unavailable") from exc
    if mask.shape != (size, size, 2) or mask.dtype.kind not in "iu":
        raise ReplayMismatch("segmentation_unavailable")
    geoms = mask[:, :, 1][mask[:, :, 0] == 5]
    counts = {name: int(np.count_nonzero(np.isin(geoms, [i for i, owner in owners.items() if owner == name])))
              for name in targets}
    if min(counts.values()) < minimum:
        raise ReplayMismatch("insufficient_visibility")
    return counts


def _reset(env, group, config, data, groups, shifts, expected, reference):
    env.seed(int(group.attrs["env_seed"]))
    env.reset()
    if (env.env.control_freq != group.attrs["control_freq"]
            or json.loads(_controller_config_json(env.robots[0])) != json.loads(group.attrs["controller_config_json"])):
        raise ReplayMismatch("controller_mismatch")
    if set(env.env.objects_dict) != set(data["names"]):
        raise ReplayMismatch("object_names_mismatch")
    initial = _translate(env, data["init"], shifts)
    obs = env.set_init_state(initial.copy())
    if not np.array_equal(initial, env.get_sim_state()):
        raise ReplayMismatch("initial_state_mismatch")
    owners = _geom_owners(env)
    warmup = []
    for step in range(config["num_steps_wait"]):
        warmup.append(_contacts(env, owners, groups, expected, step=step, warmup=True,
                                 reference=None if reference is None else reference[step]))
        obs, _, done, _ = env.step(DUMMY_ACTION)
        if done:
            raise ReplayMismatch("terminated_during_warmup")
    return obs, owners, warmup


def _check_frame(frame, group, start, original_image, atol, rgb_mae):
    if frame["state"].shape != (8,) or not np.allclose(frame["state"], group["state"][start], atol=atol, rtol=0):
        raise ReplayMismatch("proprio_mismatch")
    errors = {}
    for key in ("image", "wrist_image"):
        image, source = frame[key], group[key][start]
        if image.shape != source.shape or image.dtype != np.uint8 or source.dtype != np.uint8:
            raise ReplayMismatch("camera_format_mismatch")
        errors[key] = float(np.abs(image.astype(np.int16) - source).mean())
        if original_image is None and errors[key] > rgb_mae:
            raise ReplayMismatch("rgb_mismatch")
        if original_image is not None and key == "image" and (
                np.array_equal(image, original_image) or np.array_equal(image, source)):
            raise ReplayMismatch("unchanged_image")
    return errors


def replay_window(env, group, config, window, groups, *, targets=(), atol=1e-5, layout_atol=.003,
                  min_visible_pixels=16, rgb_mae=0.):
    """Return the exchanged query, original and exchanged centres, and audit metrics.

    groups contains two bottom-to-top tuples of movable names. Each target
    belongs to one stack, defaulting to the two roots. Goals are frozen at
    query start, in HDF5 object_names order. ReplayMismatch is a quality skip.
    rgb_mae bounds original per-camera mean absolute error in uint8 levels.
    Invalid HDF5 evidence, input or configuration is a hard error.
    """
    if (len(groups) != 2 or any(not stack or isinstance(stack, str) for stack in groups)
            or not np.isfinite([atol, layout_atol, rgb_mae]).all() or min(atol, layout_atol) < 0
            or not 0 <= rgb_mae <= 255
            or type(min_visible_pixels) is not int or min_visible_pixels <= 0):
        raise ValueError("Expected two stacks, nonnegative tolerances and a positive pixel count")
    moved = [name for stack in groups for name in stack]
    targets = tuple(targets) or tuple(stack[0] for stack in groups)
    if (len(set(moved)) != len(moved) or len(set(targets)) != 2 or len(targets) != 2
            or any(len(set(stack).intersection(targets)) != 1 for stack in groups)):
        raise ValueError("Expected disjoint stacks with one target per stack")
    picked = window["trajectory_picked_object_id"]
    alternate = next(name for name in targets if name != picked)
    data, actions = _recording(group, window, dict(target_object_id=picked, distractor_object_id=alternate))
    names = data["names"]
    if not set(moved).issubset(names) or len(names) != len(set(names)):
        raise ValueError("Missing or ambiguous movable object")
    start = len(data["prefix"])
    commands = np.concatenate((data["prefix"], actions))
    indices = [names.index(name) for name in moved]
    original_eef = np.empty_like(data["eef"], dtype=float)
    shifts, expected, original_image = {}, None, None
    diagnostics = {}
    reference = None
    for branch in ("original", "swap"):
        swapped = branch == "swap"
        try:
            obs, owners, warmup = _reset(env, group, config, data, groups, shifts, expected, reference)
            if not swapped:
                reference = warmup
            reader = _reader(env, config)
            ids = [env.env.obj_body_id[name] for name in names]
            offset = np.array([shifts.get(name, np.zeros(3)) for name in moved])
            max_motion = max_rotation = max_eef = max_xy = 0.
            for t in range(len(commands) + 1):
                if t:
                    obs, _, done, _ = env.step(commands[t - 1].tolist())
                    if done:
                        raise ReplayMismatch("terminated_during_history" if t <= start else "terminated_during_window")
                state = env.get_sim_state()
                eef = np.asarray(obs["robot0_eef_pos"])
                xyz = env.sim.data.body_xpos[ids]
                quats = env.sim.data.body_xquat[ids][indices]
                if eef.shape != (3,) or not all(np.isfinite(v).all() for v in (state, eef, xyz, quats)):
                    raise ReplayMismatch("invalid_state")
                if not swapped and (np.shape(state) != data["states"][t].shape
                                    or not np.allclose(state, data["states"][t], rtol=0, atol=atol)):
                    raise ReplayMismatch("history_mismatch" if t <= start else "baseline_mismatch")
                error = eef - data["eef"][t]
                if not swapped:
                    original_eef[t] = eef
                # Bound the pair directly, as well as each replay versus
                # the recording, even if their errors have opposite signs.
                pair_error = eef - original_eef[t]
                xy_error = float(max(np.linalg.norm(v[:2]) for v in (error, pair_error)))
                max_xy = max(max_xy, xy_error)
                max_eef = max(max_eef, float(np.linalg.norm(error)), float(np.linalg.norm(pair_error)))
                if max_eef > atol:
                    raise ReplayMismatch("eef_divergence")
                supports = _contacts(env, owners, groups, expected, step=t)
                if not t and not swapped:
                    settled_xyz = xyz.copy()
                    settled_quats = quats.copy()
                    expected = supports
                # Compare to a fixed post-warmup pose, never recalibrate at
                # a later query where the arm might already have disturbed it.
                motion = np.linalg.norm(xyz[indices] - settled_xyz[indices] - offset, axis=1)
                dot = np.clip(np.abs(np.sum(quats * settled_quats, axis=1)), 0, 1)
                max_motion = max(max_motion, float(np.max(motion)))
                max_rotation = max(max_rotation, float(np.degrees(2 * np.arccos(dot.min()))))
                if max_motion > layout_atol or max_rotation > 5:
                    raise ReplayMismatch("unstable_layout")
                if t == start:
                    frame = reader.read(obs)
                    errors = _check_frame(frame, group, start, original_image, atol, rgb_mae)
                    goals = xyz.copy()
                    target_layout = data["objects"].copy()
                    target_layout[indices] += offset
                    layout_error = float(np.linalg.norm(goals - target_layout, axis=1).max())
                    if layout_error > (layout_atol if swapped else atol):
                        raise ReplayMismatch("layout_mismatch")
                    pixels = _visibility(env, owners, targets, config["render_size"], min_visible_pixels)
                    if not swapped:
                        original_goals = goals
                        original_image = frame["image"]
            diagnostics[branch] = dict(visible_pixels=pixels, max_motion_m=max_motion, max_rotation_deg=max_rotation,
                                       warmup_depths_m=warmup,
                                       max_eef_error_m=max_eef, max_eef_xy_error_m=max_xy, layout_error_m=layout_error,
                                       endpoint_xy_error_m=xy_error, rgb_mae_vs_source=errors,
                                       support_z_m={name: h for name, (_, h) in expected.items()})
            if not swapped:
                shifts, expected = _exchange(groups, dict(zip(names, settled_xyz)), expected)
        except ReplayMismatch as exc:
            error = ReplayMismatch(branch + "_" + str(exc))
            if hasattr(exc, "detail"):
                error.detail = dict(exc.detail, branch=branch)
            raise error from exc
    return dict(image=frame["image"], wrist_image=frame["wrist_image"], state=frame["state"], actions=actions,
                start_eef=frame["obs/ee_pos"], endpoint=eef.copy(), original_goals=original_goals, goals=goals,
                object_names=names, diagnostics=diagnostics)
