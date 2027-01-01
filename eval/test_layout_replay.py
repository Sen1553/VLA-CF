"""Paired replay against real HDF5 and a deterministic contact/render fixture."""

import hashlib
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval import layout_replay as replay


NAMES = ("box", "can", "bowl", "plate")
GROUPS = (("box", "bowl"), ("can",))
TARGETS = ("bowl", "can")
CONFIG = dict(num_steps_wait=2, render_size=8, resize_size=8)
WINDOW = dict(window_start=5, policy_query_id=1, window_length=5, scene_id="scene", split_group_id="group",
              trajectory_picked_object_id="bowl")
XYZ = np.array([[.1, .1, .03], [.35, -.2, .28], [.1, .1, .07], [.5, .2, .01]])
RGB = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
INITIAL = np.r_[0., -1., np.c_[XYZ, np.tile([1., 0., 0., 0.], (4, 1))].ravel(), np.arange(25) * .01]
INITIAL[9] -= .0004  # Can rolls 0.4 mm while settling.


def _eef(t):
    return np.array([.01 * t, .07, .5])


def _record(group):
    group.file.attrs["schema_version"] = "libero_cf_pick_v1"
    group.attrs.update(status="complete", end_reason="pick_complete", pick_valid=True, actual_picked_object_id="bowl",
                       num_samples=10, num_observations=11, env_seed=7, control_freq=20, controller_config_json="{}",
                       scene_id="scene", split_group_id="group",
                       init_state_sha256=hashlib.sha256(INITIAL.astype("<f8").tobytes()).hexdigest())
    group["object_names"] = np.asarray(NAMES, dtype="S")
    group["source_init_state"] = INITIAL
    states = np.tile(INITIAL, (11, 1))
    states[:, 0] = np.arange(2, 13)
    states[:, 9] += .0004
    group["states"] = states
    group["obs/ee_pos"] = np.array([_eef(t) for t in range(11)])
    group["state"] = np.c_[group["obs/ee_pos"][:], np.zeros((11, 3)), np.full((11, 2), .04)]
    group["label_evidence/object_positions"] = np.tile(XYZ, (11, 1, 1))
    group["image"] = np.tile(RGB[::-1, ::-1], (11, 1, 1, 1))
    group["wrist_image"] = group["image"][:] + 1
    actions = np.arange(70, dtype=float).reshape(10, 7) / 123.
    actions[:, -1] = -1.
    group["actions"] = actions
    group["policy_query_id"] = np.repeat([0, 1], 5)
    group["policy_query_step"] = np.tile(np.arange(5), 2)
    for i in range(2):
        query = group.create_group("policy_queries/query_{:06d}".format(i))
        query.attrs.update(observation_index=i * 5, executed_steps=5)
        query["actions"] = np.vstack((actions[i*5:i*5+5], np.full((1, 7), 999.)))


def _contact(a, b, height=0., nz=1., dist=0.):
    return NS(geom1=a, geom2=b, frame=[0, 0, nz], dist=dist, pos=[0, 0, height])


class Env:
    """Table 0 and cabinet 5 are static. Visual geom 6 is welded to bowl 3."""

    def __init__(self, fault=None):
        self.env, self.control_freq, self.fault = self, 20, fault
        self.seeds, self.initials, self.actions = [], [], []
        self.robots = [NS(controller_config={}, gripper=object())]
        self.objects_dict = {name: NS(joints=[name]) for name in NAMES}
        self.obj_body_id = {name: i + 1 for i, name in enumerate(NAMES)}
        model = NS(body_weldid=[0, 1, 2, 3, 4, 0, 3, 7], geom_bodyid=np.arange(8),
                   get_joint_qpos_addr=lambda n: (1 + 7*NAMES.index(n), 8 + 7*NAMES.index(n)))
        self.sim = NS(model=model, render=self.render,
                      data=NS(qpos=np.zeros(29), body_xpos=np.zeros((8, 3)), body_xquat=np.zeros((8, 4))))

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        self.t = -2
        self.swap = bool(self.initials)

    def _check_grasp(self, *_):
        return False

    def set_init_state(self, initial):
        self.initials.append(initial.copy())
        self.state = initial
        self.sim.data.qpos = initial[1:30]
        return self._obs()

    def get_sim_state(self):
        return self.state.copy()

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        self.state[0] += 1
        if self.t == 0:
            self.state[9] += .0004
        done = self.swap and self.fault == "done" and self.t == 7
        return self._obs(), 0, done, {}

    def _obs(self):
        data = self.sim.data
        data.time = self.state[0]
        pose = data.qpos[1:].reshape(4, 7)
        data.body_xpos[1:5] = pose[:, :3]
        data.body_xquat[1:5] = pose[:, 3:]
        lower, upper = (2, 1) if self.swap else (1, 2)
        contacts = [_contact(0, lower, -.0001, dist=-.0002), _contact(upper, 5, .2, -1.), _contact(1, 3)]
        eef = _eef(self.t)
        if not self.swap and self.t == 8 and self.fault == "baseline":
            self.state[-1] += .01
        if self.swap and self.t == 2 and self.fault == "eef":
            eef[0] += .01
        if self.t == 10 and self.fault == "opposite":
            eef[1] += .000006 if self.swap else -.000006
        if self.swap and self.t == -1 and self.fault == "penetration":
            contacts[0].dist = -.01
        if self.fault in ("transient", "deeper", "late", "persistent") and (
                self.t == -2 or (self.fault == "persistent" and self.t == 0)
                or (self.fault == "late" and self.swap and self.t == -1)):
            # Geom 1 is the same box before/after the exchange. Its support
            # moves from table to cabinet. Preserve the surface point.
            depth = .012 if self.swap and self.fault == "deeper" else .009
            contacts[1 if self.swap else 0] = _contact(5 if self.swap else 0, 1,
                                                       (.2 if self.swap else 0.) - depth / 2, dist=-depth)
        if self.t == -2 and self.fault == "early_robot":
            contacts.append(_contact(1, 7, dist=-.012))
        if self.t == -2 and self.fault == "early_stack":
            contacts[-1].dist = -.01
        if self.t == -2 and self.fault == "nan":
            contacts[0].dist = np.nan
        if self.swap and self.t == 9:
            if self.fault == "stack":
                contacts.pop()
            if self.fault == "wall":
                contacts[-1].frame[2] = 0.
            if self.fault == "missing":
                contacts.pop(0)
            if self.fault == "robot":
                contacts.append(_contact(6, 7))
            if self.fault == "robot_plate":
                contacts.append(_contact(7, 4))
            if self.fault == "plate":
                contacts.append(_contact(1, 4))
            if self.fault == "side":
                contacts[1].frame[2] = 0.
            if self.fault == "wrong":
                contacts[0].geom1 = 5
            if self.fault == "tilt":
                data.body_xquat[3] = [0., 1., 0., 0.]
            if self.fault == "drift":
                data.body_xpos[1, 1] += .02
        data.contact, data.ncon = contacts, len(contacts)
        delta = 10 if self.swap and self.fault != "unchanged" else 0
        return dict(robot0_eef_pos=eef, robot0_eef_quat=np.array([0., 0., 0., 1.]),
                    robot0_gripper_qpos=np.array([.04, .04]), robot0_joint_pos=np.zeros(7),
                    agentview_image=RGB + delta, robot0_eye_in_hand_image=RGB + 1 + delta)

    def render(self, width, height, camera_name, segmentation):
        assert (width, height, camera_name, segmentation) == (8, 8, "agentview", True)
        mask = np.full((8, 8, 2), -1, dtype=np.int32)
        mask[:2] = [5, 6]
        mask[2:5] = [5, 2]
        if self.fault == ("hidden_swap" if self.swap else "hidden_original"):
            mask[0, 0, 0] = 6  # Same numeric id, but a site, leaving only 15 pixels.
        return mask


def _reader(env, config):
    tools = NS(convert_to_uint8=lambda x: x, resize_with_pad=lambda x, *_: x)
    return replay.SimulatorReader(env, replay.Args(**config), tools, lambda q: np.zeros(3))


class TestLayoutReplay(unittest.TestCase):
    def setUp(self):
        fixture = h5py.File("layout-test.hdf5", "w", driver="core", backing_store=False)
        self.addCleanup(fixture.close)
        self.group = fixture.create_group("data/demo_0")
        _record(self.group)

    def run_window(self, fault=None, **kwargs):
        self.env = Env(fault)
        with patch.object(replay, "_reader", _reader):
            return replay.replay_window(self.env, self.group, CONFIG, WINDOW, GROUPS, targets=TARGETS, **kwargs)

    def test_unchanged_history_and_swapped_settled_sites(self):
        result = self.run_window()
        self.assertEqual(self.env.seeds, [7, 7])
        commands = [replay.DUMMY_ACTION] * 2 + self.group["actions"][:].tolist()
        self.assertEqual(self.env.actions, commands * 2)
        shift = np.array([.25, -.3, .2])
        expected_initial = INITIAL.copy()
        expected_initial[2:5] += shift
        expected_initial[9:12] -= shift
        expected_initial[16:19] += shift
        np.testing.assert_allclose(self.env.initials, [INITIAL, expected_initial], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(self.group["source_init_state"][:], INITIAL)
        expected = XYZ.copy()
        expected[[0, 2]] += shift
        expected[1] -= shift
        np.testing.assert_allclose(result["original_goals"], XYZ)
        np.testing.assert_allclose(result["goals"], expected)
        self.assertEqual(result["object_names"], list(NAMES))
        np.testing.assert_array_equal(result["image"], RGB[::-1, ::-1] + 10)
        np.testing.assert_array_equal(result["wrist_image"], RGB[::-1, ::-1] + 11)
        np.testing.assert_array_equal(result["start_eef"], _eef(5))
        np.testing.assert_array_equal(result["endpoint"], _eef(10))
        np.testing.assert_array_equal(result["actions"], self.group["actions"][5:10])
        np.testing.assert_array_equal(result["state"], self.group["state"][5])
        self.assertEqual(result["diagnostics"]["swap"]["visible_pixels"], {"bowl": 16, "can": 24})
        self.assertEqual(result["diagnostics"]["swap"]["endpoint_xy_error_m"], 0.)
        json.dumps(result["diagnostics"], allow_nan=False)

    def test_physical_quality_and_mask_rejections(self):
        for fault, reason in (("robot", "unexpected_contact"), ("plate", "unexpected_contact"),
                              ("robot_plate", "unexpected_contact"),
                              ("wall", "stack_contact_lost"), ("opposite", "eef_divergence"),
                              ("stack", "stack_contact_lost"), ("missing", "missing_support"),
                              ("side", "nonhorizontal_support"), ("wrong", "wrong_support"),
                              ("penetration", "penetration"), ("drift", "unstable_layout"),
                              ("tilt", "unstable_layout"), ("done", "terminated_during_window"),
                              ("eef", "eef_divergence"), ("hidden_swap", "insufficient_visibility"),
                              ("unchanged", "unchanged_image")):
            with self.subTest(fault=fault), self.assertRaisesRegex(replay.ReplayMismatch, "^swap_" + reason + "$"):
                self.run_window(fault)

    def test_paired_warmup_uses_same_body_and_step_only(self):
        result = self.run_window("transient")
        for branch in ("original", "swap"):
            self.assertEqual(result["diagnostics"][branch]["warmup_depths_m"][0]["box"], .009)
        for fault, reason, stage, step in (
                ("persistent", "original_penetration", "policy", 0),
                ("deeper", "swap_penetration", "warmup", 0),
                ("late", "swap_penetration", "warmup", 1),
                ("penetration", "swap_penetration", "warmup", 1),
                ("early_robot", "original_unexpected_contact", "warmup", 0),
                ("early_stack", "original_penetration", "warmup", 0),
                ("nan", "original_penetration", "warmup", 0)):
            with self.subTest(fault=fault):
                with self.assertRaisesRegex(replay.ReplayMismatch, "^" + reason + "$") as error:
                    self.run_window(fault)
                detail = error.exception.detail
                self.assertEqual((detail["stage"], detail["step"]), (stage, step))
                self.assertIn("box" if fault != "penetration" else "can", detail["bodies"])
                json.dumps(detail, allow_nan=False)

    def test_original_audited_before_swap(self):
        for fault, reason in (("baseline", "baseline_mismatch"), ("hidden_original", "insufficient_visibility")):
            with self.subTest(fault=fault), self.assertRaisesRegex(replay.ReplayMismatch, "^original_" + reason + "$"):
                self.run_window(fault)
            self.assertEqual(len(self.env.initials), 1)
        self.group["wrist_image"][5] += 1
        with self.assertRaisesRegex(replay.ReplayMismatch, "original_rgb_mismatch"):
            self.run_window()
        row = self.run_window(rgb_mae=1.)
        self.assertEqual(row["diagnostics"]["original"]["rgb_mae_vs_source"]["wrist_image"], 1.)
        self.group["source_init_state"][1] = 123.
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.run_window()

    def test_same_tabletop_and_first_query(self):
        shifts, _ = replay._exchange(GROUPS, dict(zip(NAMES, XYZ)), {"box": ({0}, .0001), "can": ({0}, 0.)})
        for shift in shifts.values():
            self.assertEqual(shift[2], 0.)
        with patch.dict(WINDOW, window_start=0, policy_query_id=0):
            result = self.run_window()
        np.testing.assert_array_equal(result["start_eef"], _eef(0))
        np.testing.assert_array_equal(result["endpoint"], _eef(5))
        self.assertEqual(len(self.env.actions), 14)

    def test_non_free_or_overlapping_joints_and_malformed_groups(self):
        env = Env()
        for addr in (0, (0, 7), (21, 30)):
            env.sim.model.get_joint_qpos_addr = lambda name: addr
            with self.assertRaisesRegex(replay.ReplayMismatch, "invalid_free_joint"):
                replay._translate(env, INITIAL, {"box": np.ones(3), "can": np.ones(3)})
        with self.assertRaisesRegex(ValueError, "disjoint"):
            replay.replay_window(env, self.group, CONFIG, WINDOW, (("box", "can"), ("can",)))


if __name__ == "__main__":
    unittest.main()
