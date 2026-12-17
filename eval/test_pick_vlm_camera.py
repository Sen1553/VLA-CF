"""Projection tests with an in-memory replica of the collector's HDF5 schema."""

import unittest

import h5py
import numpy as np

from eval.pick_vlm_camera import ProjectionError, project_candidates


def _xml(cam='pos="0 0 1" quat="1 0 0 0" fovy="90"', bodies=""):
    return ('<mujoco><worldbody><camera name="agentview" ' + cam + ' />'
            + bodies + '</worldbody></mujoco>')


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        f = h5py.File("camera-test.hdf5", "w", driver="core", backing_store=False)
        self.addCleanup(f.close)
        f.attrs["image_transform"] = "main_cf.py: raw[::-1,::-1], resize_with_pad, uint8; RGB HWC"
        g = self.group = f.create_group("data/demo_0")
        g.attrs["model_file"] = _xml()
        g.create_dataset("image", (2, 224, 224, 3), dtype="u1")
        g.create_dataset("object_names", data=[b"item_a", b"item_b"])
        self.names = ["item_a", "item_b"]
        self.positions = g.create_dataset("label_evidence/object_positions", data=np.array([
            [[0.25, 0.5, 0], [-0.5, 0, 0]],
            [[0.25, 0, 0.5], [0, -0.25, 0]],
        ]))

    def test_frame_order_orientation_and_depth(self):
        np.testing.assert_allclose(project_candidates(self.group, 0, self.names),
                                   [(83.5, 55.5), (167.5, 111.5)])
        np.testing.assert_allclose(project_candidates(self.group, 1, self.names[::-1]),
                                   [(111.5, 139.5), (55.5, 111.5)])

    def test_floor_camera_and_pose_from_object04_pilot(self):
        # The raw image's bottle centers are near (135, 126) and (167, 130).
        self.group.attrs["model_file"] = _xml(
            'pos="0.896577 5.21618e-07 0.65" quat="0.618217 0.343231 0.343231 0.618218"')
        self.positions[0] = [[0.04312957, -0.0900985, 0.05462548],
                             [0.10000071, -0.1999913, 0.07270545]]
        np.testing.assert_allclose(project_candidates(self.group, 0, self.names),
                                   [(135, 126), (167, 130)], atol=0.5)

    def test_off_center_boxes_follow_body_rotation(self):
        # Box 1 is rotated 90 degrees around local Z, so its X range is
        # [0, .4]. Box 2 extends that range to .5. Visual geoms are ignored.
        self.group.attrs["model_file"] = _xml(bodies=(
            '<body name="item_a_main">'
            '<geom type="box" size=".1 .2 .1" pos=".2 0 0" quat="1 0 0 1"/>'
            '<geom type="box" size=".05 .1 .1" pos=".45 0 0"/>'
            '<geom type="box" size="2 2 2" group="1"/>'
            '</body><body name="item_b_main"><geom type="mesh"/></body>'))
        with self.assertRaisesRegex(ValueError, "object_quaternions"):
            project_candidates(self.group, 0, self.names)
        self.group.create_dataset("label_evidence/object_quaternions_wxyz", data=np.array([
            [[1., 0, 0, -1], [1., 0, 0, 0]],
            [[1., 0, 0, 0], [1., 0, 0, 0]],
        ]))
        np.testing.assert_allclose(project_candidates(self.group, 0, self.names[::-1]),
                                   [(167.5, 111.5), (83.5, 83.5)])

    def test_out_of_frame_and_behind_are_skippable(self):
        for xyz, code in (([0, 0, 1.01], "behind_camera"),
                          ([1.01, 0, 0], "outside_frame")):
            self.positions[1, 0] = xyz
            with self.assertRaises(ProjectionError) as error:
                project_candidates(self.group, 1, self.names)
            self.assertEqual(error.exception.code, code)

    def test_unsupported_camera_is_a_hard_error(self):
        for xml in ("<bad", "<mujoco/>", _xml('pos="0 0 1" quat="0 0 0 0"'),
                    _xml('pos="0 0 1" quat="1 0 0 0" fovy="180"'),
                    _xml('pos="0 0 1" quat="1 0 0 0" mode="track"'),
                    _xml('pos="0 0 1" quat="1 0 0 0" principal="1 2"')):
            self.group.attrs["model_file"] = xml
            with self.subTest(xml=xml), self.assertRaises(ValueError) as error:
                project_candidates(self.group, 0, self.names)
            self.assertNotIsInstance(error.exception, ProjectionError)
        del self.group.attrs["model_file"]
        with self.assertRaisesRegex(ValueError, "model_file"):
            project_candidates(self.group, 0, self.names)

    def test_bad_input_does_not_silently_use_a_different_object_or_frame(self):
        for t, names in ((0, ["item_a", "missing"]), (0, ["item_a", "item_a"]),
                         (-1, self.names), (2, self.names)):
            with self.assertRaises(ValueError) as error:
                project_candidates(self.group, t, names)
            self.assertNotIsInstance(error.exception, ProjectionError)
        self.positions[1, 1] = [np.nan, 0, 0]
        with self.assertRaisesRegex(ValueError, "position"):
            project_candidates(self.group, 1, self.names)
        self.group.file.attrs["image_transform"] = "raw-rgb"
        with self.assertRaisesRegex(ValueError, "image_transform"):
            project_candidates(self.group, 0, self.names)


if __name__ == "__main__":
    unittest.main()
