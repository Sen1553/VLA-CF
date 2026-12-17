"""Read two-camera VLM evidence from V2 source HDF5 or a local review export.

Only JPEGs are used for remote visual evidence. Camera calibration, world
positions, grasp metadata and absolute indices always stay local.
"""

import base64
from collections import defaultdict
from contextlib import ExitStack
import io
import json
import mmap
from pathlib import Path
import re

import h5py
import numpy as np

if __package__:
    from .pick_action_windows import _query_window, _text, _validate_episode
    from .pick_preference_dataset import PreferenceDataset
    from .pick_vlm_camera import project_candidates
    from .pick_vlm_scene import review_inventory, scene_inventory
    from .pick_window_labels import DIRECTIONAL_VERSION
    from .visualize_pick_windows import _jpeg
else:
    from pick_action_windows import _query_window, _text, _validate_episode
    from pick_preference_dataset import PreferenceDataset
    from pick_vlm_camera import project_candidates
    from pick_vlm_scene import review_inventory, scene_inventory
    from pick_window_labels import DIRECTIONAL_VERSION
    from visualize_pick_windows import _jpeg


def _usable(row, first_close):
    # Allow a trajectory's locally ambiguous motion to be reconsidered. Never
    # use contact or a transition to another attempt as extra visual evidence.
    return (row["window_start"] + 5 < row["first_pick_observation_index"]
            and (first_close is None or row["window_start"] + 5 < first_close)
            and row["attempt_start"] == 0
            and (row["label_status"] == "auto_labeled"
                 or row["abstain_reason"] in ("ambiguous_motion", "local_target_not_confirmed",
                                               "insufficient_target_progress")))


def _check_pair(pair):
    from PIL import Image

    prefix = "data:image/jpeg;base64,"
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("Expected two camera frames in review")
    for url in pair:
        if not isinstance(url, str) or not url.startswith(prefix):
            raise ValueError("Expected an embedded JPEG in review")
        raw = base64.b64decode(url[len(prefix):], validate=True)
        if not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
            raise ValueError("Invalid review JPEG")
        with Image.open(io.BytesIO(raw), formats=["JPEG"]) as image:
            image.load()
    return tuple(pair)


class FrameReader:
    """Use as a context manager. Inputs to info() and frames() are V2 rows."""

    def __init__(self, preferences_dir, review_html=None):
        self.preferences_dir = Path(preferences_dir)
        self.review_html = Path(review_html) if review_html is not None else None

    def __enter__(self):
        index = PreferenceDataset(self.preferences_dir)
        if index.manifest["label_version"] != DIRECTIONAL_VERSION:
            raise ValueError("Expected directional_approach_v2 preferences")
        self._rows = {}
        self._episodes = defaultdict(dict)
        for row in index.iter_review_windows():
            episode = self._episodes[row["source_id"], row["trajectory_id"]]
            if row["window_length"] != 5 or row["window_start"] in episode:
                raise ValueError("Expected unique five-step windows per trajectory")
            episode[row["window_start"]] = self._rows[row["window_id"]] = row
        self._meta = {}
        self._inventories = {}
        self._files = {}
        with ExitStack() as stack:
            if self.review_html is None:
                for source in index.validate_sources(check_hash=True):
                    f = stack.enter_context(h5py.File(source["path"], "r"))
                    if _text(f.attrs.get("schema_version")) != "libero_cf_pick_v1":
                        raise ValueError("Unknown HDF5 schema")
                    self._files[source["source_id"]] = f
                self._read_hdf_info()
            else:
                fp = stack.enter_context(self.review_html.open("rb"))
                self._page = stack.enter_context(mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ))
                self._read_review_info()
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *args):
        self._stack.close()

    def _read_hdf_info(self):
        for key, episode in self._episodes.items():
            source, demo = key
            g = self._files[source]["data/" + demo]
            n = _validate_episode(g)
            first = int(g.attrs.get("first_pick_observation_index", g.attrs.get("pick_end_observation_index", -1)))
            if not 0 < first <= n:
                raise ValueError("{}: invalid first pick".format(key))
            for w in episode.values():
                start, _ = _query_window(g, w["policy_query_id"], 5, n)
                if (start != w["window_start"] or first != w["first_pick_observation_index"]
                        or _text(g.attrs["actual_picked_object_id"]) != w["trajectory_picked_object_id"]
                        or any(_text(g.attrs[k]) != w[k] for k in ("scene_id", "split_group_id"))):
                    raise ValueError("{}: HDF5 window mismatch".format(w["window_id"]))
            # A command at action t is first visible at observation t+1.
            closed = np.flatnonzero(g["actions"][:first, 6] > 0)
            self._meta[key] = {"task": _text(g.attrs.get("task_key", g.attrs["scene_id"])),
                               "first_close": int(closed[0]) + 1 if closed.size else None}

    def _read_review_info(self):
        # Generated HTML contains JSON, never run its JavaScript. Map the frame
        # byte ranges once so a shuffled sample doesn't reparse the whole page.
        tag = b'<script id="pick-data" type="application/json">'
        start = self._page.find(tag)
        end = self._page.find(b"</script>", start + len(tag))
        if start < 0 or end < 0:
            raise ValueError("Missing pick-data in review HTML")
        data = json.loads(self._page[start + len(tag):end])
        if data["version"] != DIRECTIONAL_VERSION:
            raise ValueError("Review requires directional_approach_v2")
        remaining = set(self._rows)
        self._number = {}
        self._review_names = {}
        for x in data["windows"]:
            w = self._rows.get(x["id"])
            key = x["source"], x["demo"]
            i = x["episode"]
            if x["id"] not in remaining or type(i) is not int or not 0 <= i < len(data["episodes"]):
                raise ValueError("Duplicate or unknown review window/episode")
            remaining.remove(x["id"])
            e = data["episodes"][i]
            meta = {"task": e["task"], "first_close": x["first_close"]}
            close = meta["first_close"]
            if close is not None and (type(close) is not int or not 0 < close <= x["first"]):
                raise ValueError("Invalid first close in review")
            if (key != (e["source"], e["demo"]) or key != (w["source_id"], w["trajectory_id"])
                    or self._number.setdefault(key, i) != i or self._meta.setdefault(key, meta) != meta
                    or x["query"] != w["policy_query_id"] or x["start"] != w["window_start"]
                    or x["end"] != w["window_start"] + 5 or x["first"] != w["first_pick_observation_index"]
                    or x["target"] != w["trajectory_picked_object_id"] or x["attempt"] != w["attempt_start"]
                    or x["reason"] != w["abstain_reason"] or x["split"] != w["split"]):
                raise ValueError("{}: review window mismatch".format(x["id"]))
            names = tuple(sorted(obj["name"] for obj in x["objects"]))
            if self._review_names.setdefault(key, names) != names:
                raise ValueError("Inconsistent review object names within one episode")
        if remaining:
            raise ValueError("Missing windows in review HTML")
        self._frames = {}
        for block in re.finditer(rb'<script type="application/json" id="frames-(\d+)">', self._page):
            i = int(block[1])
            stop = self._page.find(b"</script>", block.end())
            if i in self._frames or stop < 0:
                raise ValueError("Duplicate or incomplete review frame block")
            # A single episode at a time keeps memory bounded even for full
            # review pages containing every observation between query boundaries.
            self._frames[i] = block.end(), stop
        self._last, self._media = None, None

    def info(self, window):
        row = self._rows[window["window_id"]]
        if any(window[k] != row[k] for k in ("source_id", "trajectory_id", "policy_query_id",
                                             "window_start", "window_length", "trajectory_picked_object_id")):
            raise ValueError("Window identity differs from V2 index")
        key = row["source_id"], row["trajectory_id"]
        offsets = []
        close = self._meta[key]["first_close"]
        if _usable(row, close):
            offsets = [0, 5]
            for step, offset in ((-5, -5), (5, 10)):
                start = row["window_start"] + step
                neighbor = self._episodes[key].get(start)
                if neighbor and _usable(neighbor, close):
                    offsets.append(offset)
        return dict(self._meta[key], offsets=sorted(offsets))

    def inventory(self, window):
        """Read once per episode, independently of the pair and its outcome."""
        meta = self.info(window)
        key = window["source_id"], window["trajectory_id"]
        if key not in self._inventories:
            if self.review_html is not None:
                inventory = review_inventory(meta["task"], self._review_names[key])
            else:
                group = self._files[key[0]]["data/" + key[1]]
                names = [_text(n) for n in group["object_names"][:]]
                inventory = scene_inventory(names, _text(group.attrs.get("bddl_file_content", "")))
            self._inventories[key] = inventory
        return self._inventories[key]

    def projected_points(self, window, names):
        """Read only the matched start observation for the numbered reference."""
        if self.review_html is not None:
            raise ValueError("Numbered references need original HDF5 camera and world coordinates")
        if not self.info(window)["offsets"]:
            raise ValueError("Window excluded from VLM review")
        group = self._files[window["source_id"]]["data/" + window["trajectory_id"]]
        return project_candidates(group, window["window_start"], names)

    def frames(self, window):
        offsets = self.info(window)["offsets"]
        if not offsets:
            raise ValueError("Window excluded from VLM review")
        source, demo, t = window["source_id"], window["trajectory_id"], window["window_start"]
        if self.review_html is None:
            group = self._files[source]["data/" + demo]
            return {k: tuple(_jpeg(group[camera][t + k]) for camera in ("image", "wrist_image")) for k in offsets}
        i = self._number[source, demo]
        if self._last != i:
            if i not in self._frames:
                raise ValueError("Missing review episode frames")
            start, end = self._frames[i]
            self._media = json.loads(self._page[start:end])
            if not isinstance(self._media, dict):
                raise ValueError("Invalid review frame block")
            self._last = i
        return {k: _check_pair(self._media.get(str(t + k))) for k in offsets}
