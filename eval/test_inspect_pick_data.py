"""Read-only viewer contracts using real temporary HDF5 files, PNGs and MP4s."""

import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from PIL import Image

from eval import inspect_pick_data as viewer


def camera_frame(index, wrist=False, size=8):
    """Asymmetric quadrants make a second flip or a camera swap observable."""
    result = np.empty((size, size, 3), dtype=np.uint8)
    offset = 30 if wrist else 0
    midpoint = size // 2
    result[:midpoint, :midpoint] = [10 + index + offset, 20, 30]
    result[:midpoint, midpoint:] = [40, 50 + index + offset, 60]
    result[midpoint:, :midpoint] = [70, 80, 90 + index + offset]
    result[midpoint:, midpoint:] = [100 + index + offset, 110, 120]
    return result


def add_episode(data, name="demo_0", *, actions=2, observations=None,
                stored_actions=None, stored_state=None, stored_images=None,
                cameras=("main", "wrist"), match=1, valid=True,
                status="complete", reason="pick_complete", size=8):
    observations = actions + 1 if observations is None else observations
    stored_actions = actions if stored_actions is None else stored_actions
    stored_state = observations if stored_state is None else stored_state
    stored_images = observations if stored_images is None else stored_images
    group = data.create_group(name)
    group.attrs.update({
        "num_samples": actions, "num_observations": observations,
        "pick_matches_prompt": match, "pick_valid": valid, "status": status,
        "end_reason": reason, "requested_object_id": "milk_1",
        "actual_picked_object_id": "milk_1" if match == 1 else "ketchup_1" if valid else "",
        "task_id": 3, "init_state_id": 4, "repeat_id": 0, "control_freq": 20,
    })
    group.create_dataset("actions", data=np.arange(stored_actions * 7).reshape(stored_actions, 7) + 10)
    state = np.repeat(np.arange(stored_state, dtype=float)[:, None], 8, axis=1)
    # An uncommitted suffix must never become a selected observation.
    if stored_state > observations:
        state[observations:] = 987654.0
    group.create_dataset("state", data=state)
    group.create_dataset("sim_time", data=np.arange(stored_state) / 20.0)
    obs = group.create_group("obs")
    obs.create_dataset("ee_pos", data=state[:, :3])
    obs.create_dataset("gripper_states", data=state[:, :2])
    for camera, field, alias in (("main", "image", "agentview_rgb"),
                                  ("wrist", "wrist_image", "eye_in_hand_rgb")):
        if camera in cameras:
            frames = np.asarray([camera_frame(i, camera == "wrist", size) for i in range(stored_images)],
                                dtype=np.uint8).reshape(stored_images, size, size, 3)
            ds = group.create_dataset(field, data=frames)
            obs[alias] = ds
    group.create_dataset("object_names", data=np.asarray(["milk_1", "ketchup_1"], dtype=h5py.string_dtype()))
    evidence = group.create_group("label_evidence")
    evidence.create_dataset("grasp_contact", data=np.zeros((stored_state, 2), dtype=bool))
    evidence.create_dataset("stable_count", data=np.zeros((stored_state, 2), dtype=np.int32))
    return group


class InspectPickDataTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / "picks.hdf5"

    @contextlib.contextmanager
    def create_file(self, path=None):
        with h5py.File(path or self.path, "w") as handle:
            handle.attrs.update({"schema_version": "libero_cf_pick_v1", "run_status": "complete",
                                 "suite": "libero_cf_object", "model_name": "fake_policy",
                                 "summary_json": '{"pick_complete": 999999}'})
            yield handle.create_group("data")

    def inspect(self, path=None, **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            viewer.inspect_pick_data(viewer.Args(hdf5_path=path or self.path, **kwargs))
        return output.getvalue()

    def digest(self, path=None):
        return hashlib.sha256((path or self.path).read_bytes()).hexdigest()

    def test_export_videos_uses_committed_main_frames_only_and_skips_existing(self):
        import imageio.v2 as imageio

        with self.create_file() as data:
            add_episode(data, "demo_0", stored_images=4, size=32)
            add_episode(data, "demo_1", status="collecting", reason="incomplete")
            add_episode(data, "demo_2", valid=False, reason="no_pick_timeout", size=32)
        before = self.digest()
        directory = self.directory / "picks_videos"
        self.inspect(demo="demo_0", export_videos=True)
        video = directory / "demo_0.mp4"
        self.assertEqual(list(directory.iterdir()), [video])
        with imageio.get_reader(str(video)) as reader:
            self.assertEqual(reader.get_meta_data()["fps"], 20)
            frames = list(iter(reader))
        self.assertEqual(len(frames), 3)
        self.assertLess(np.abs(np.asarray(frames[0], dtype=float) - camera_frame(0, size=32)).mean(), 8)
        video.write_bytes(b"already exported")
        output = self.inspect(export_videos=True, list_limit=1)
        self.assertIn("saved=1, existing=1, incomplete=1, failed=0", output)
        self.assertEqual(video.read_bytes(), b"already exported")
        self.assertTrue((directory / "demo_2.mp4").is_file())
        self.assertFalse((directory / "demo_1.mp4").exists())
        self.assertEqual(self.digest(), before)

    def test_export_reports_missing_frames_and_preserves_source(self):
        with self.create_file() as data:
            add_episode(data, stored_images=1, observations=3)
        before = self.digest()
        with self.assertRaisesRegex(RuntimeError, "MP4 export failed for: demo_0"):
            self.inspect(export_videos=True)
        self.assertFalse((self.directory / "picks_videos/demo_0.mp4").exists())
        self.assertEqual(self.digest(), before)

    def test_overview_recounts_outcomes_and_sorts_demo_numbers_naturally(self):
        with self.create_file() as data:
            add_episode(data, "demo_10", match=0)
            add_episode(data, "demo_2", match=1)
            add_episode(data, "demo_3", match=-1)
            add_episode(data, "demo_4", match=-1, valid=False, reason="no_pick_timeout")
            add_episode(data, "demo_5", match=0, valid=True, status="error", reason="error")
        before = self.digest()
        output = self.inspect(list_limit=0)
        self.assertIn("Trajectories: 5; valid picks: 3; match: 1; wrong object: 1; unknown pick/match: 3", output)
        self.assertIn("'pick_complete': 3", output)
        self.assertIn("'no_pick_timeout': 1", output)
        self.assertIn("'error': 1", output)
        self.assertNotIn("999999", output)
        names = [line.split(" | ")[0] for line in output.splitlines() if line.startswith("demo_")]
        self.assertEqual(names, ["demo_2", "demo_3", "demo_4", "demo_5", "demo_10"])
        self.assertEqual(self.digest(), before)

    def test_terminal_frame_has_the_correct_incoming_action_and_no_outgoing_action(self):
        with self.create_file() as data:
            add_episode(data)
        output = self.inspect(demo="demo_0", frame=-1)
        self.assertIn("Observation [2]", output)
        self.assertIn("Incoming actions[1] (led to this observation): [17 18 19 20 21 22 23]", output)
        self.assertIn("No outgoing executed action", output)
        self.assertNotIn("Outgoing executed actions[", output)
        first = self.inspect(demo="demo_0", frame=0, window_length=1)
        self.assertNotIn("Incoming actions[", first)
        self.assertIn("Outgoing executed actions[0:1]", first)

    def test_uncommitted_extra_rows_are_excluded_from_frame_selection(self):
        with self.create_file() as data:
            add_episode(data, actions=2, observations=3, stored_actions=4, stored_state=5, stored_images=5)
        output = self.inspect(demo="demo_0", frame=-1)
        self.assertIn("Available committed observations: 3 / 3", output)
        self.assertIn("image: committed=3, stored=5", output)
        self.assertIn("actions: committed=2, stored=4", output)
        self.assertIn("Observation [2]", output)
        self.assertNotIn("987654", output)
        self.assertIn("No outgoing executed action", output)
        with self.assertRaisesRegex(ValueError, "outside 3 available committed observations"):
            self.inspect(demo="demo_0", frame=3)

    def test_truncated_camera_limits_selection_to_available_committed_rows(self):
        with self.create_file() as data:
            add_episode(data, actions=4, observations=5, stored_state=5, stored_images=3)
        output = self.inspect(demo="demo_0", frame=-1)
        self.assertIn("image: committed=5, stored=3", output)
        self.assertIn("Available committed observations: 3 / 5", output)
        self.assertIn("Observation [2]", output)
        with self.assertRaisesRegex(ValueError, "outside 3 available committed observations"):
            self.inspect(demo="demo_0", frame=4)

    def test_zero_observation_error_skips_frame_and_preview_without_crashing(self):
        with self.create_file() as data:
            add_episode(data, actions=0, observations=0, cameras=(), valid=False,
                        match=-1, status="error", reason="error")
        output = self.inspect(demo="demo_0", preview=True)
        self.assertIn("Available committed observations: 0 / 0", output)
        self.assertIn("No committed observation is available", output)
        self.assertFalse((self.directory / "picks_preview").exists())

    def test_missing_cameras_still_allow_numeric_inspection(self):
        with self.create_file() as data:
            add_episode(data, cameras=())
        output = self.inspect(demo="demo_0", frame=1, preview=True)
        self.assertIn("Available committed observations: 3 / 3", output)
        self.assertIn("state[1] = [1.", output)
        self.assertIn("Incoming actions[0]", output)
        self.assertIn("No camera datasets available; skipping preview.", output)
        self.assertFalse((self.directory / "picks_preview").exists())

    def test_dataset_listing_includes_both_hard_link_names(self):
        with self.create_file() as data:
            add_episode(data)
        output = self.inspect(demo="demo_0")
        self.assertIn("obs/agentview_rgb -> image [hard link]", output)
        self.assertIn("wrist_image: shape=", output)
        self.assertIn("obs/eye_in_hand_rgb -> wrist_image [hard link]", output)

    def test_preview_includes_first_last_selected_and_preserves_camera_orientation(self):
        with self.create_file() as data:
            add_episode(data, actions=6, size=224)
        before = self.digest()
        output = self.inspect(demo="demo_0", frame=3, preview=True, preview_frames=2)
        self.assertIn("observations [0, 3, 6]", output)
        preview = self.directory / "picks_preview/demo_0_overview.png"
        with Image.open(preview) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (484, 844))
            for row, frame in enumerate((0, 3, 6)):
                # Native 224px inputs are not resampled, so quadrant pixels are exact.
                top = 64 + row * 260 + 24
                for column, wrist in enumerate((False, True)):
                    left = 12 + column * 236
                    expected = camera_frame(frame, wrist, 224)
                    for x, y in ((20, 20), (200, 20), (20, 200), (200, 200)):
                        self.assertEqual(image.getpixel((left + x, top + y)), tuple(expected[y, x]))
        self.assertEqual(self.digest(), before)

    def test_single_camera_preview_shows_available_stream(self):
        with self.create_file() as data:
            add_episode(data, cameras=("main",), size=224)
        output = self.inspect(demo="demo_0", frame=1, preview=True, preview_frames=1)
        self.assertIn("observations [1]", output)
        with Image.open(self.directory / "picks_preview/demo_0_overview.png") as image:
            self.assertEqual(image.size, (484, 324))
            self.assertEqual(image.getpixel((32, 108)), tuple(camera_frame(1, size=224)[20, 20]))

    def test_invalid_demo_and_frame_have_actionable_errors(self):
        with self.create_file() as data:
            add_episode(data)
        with self.assertRaisesRegex(ValueError, "Unknown trajectory 'demo_999'.*overview"):
            self.inspect(demo="demo_999")
        for index in (3, -4):
            with self.subTest(frame=index), self.assertRaisesRegex(ValueError, "outside 3 available committed observations"):
                self.inspect(demo="demo_0", frame=index)
        with self.assertRaisesRegex(ValueError, "Use --args.demo"):
            self.inspect(preview=True)

    def test_preview_refuses_to_overwrite_an_input_with_png_extension(self):
        collision = self.directory / "demo_0_overview.png"
        with self.create_file(collision) as data:
            add_episode(data)
        before = self.digest(collision)
        with self.assertRaisesRegex(ValueError, "must not overwrite the input HDF5"):
            self.inspect(collision, demo="demo_0", preview=True, output_dir=self.directory)
        self.assertEqual(self.digest(collision), before)
        with h5py.File(collision, "r") as handle:
            self.assertEqual(handle["data/demo_0/actions"].shape, (2, 7))


if __name__ == "__main__":
    unittest.main()
