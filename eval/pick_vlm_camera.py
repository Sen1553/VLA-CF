"""Project LIBERO instances onto a saved agentview frame, with no simulator.

The collector records the compiled scene XML and per-frame object poses.
Those are enough for a fixed camera. These are projected 3-D anchors, not
segmentation masks: they can fall behind another object or the gripper.
"""

from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np


_IMAGE_TRANSFORM = "main_cf.py: raw[::-1,::-1], resize_with_pad, uint8; RGB HWC"


class ProjectionError(ValueError):
    """This pair cannot be located in this frame. Other pairs may be valid."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _vec(value, size):
    v = np.array(value.split(), dtype=np.float64)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError("Invalid MJCF vector")
    return v


def _rotation(quat):
    """MuJoCo quaternions are wxyz, rotating local axes into parent axes."""
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid MuJoCo quaternion")
    w, x, y, z = quat / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


def _box_center(body):
    # Some assets, notably the black bowls, have their origins at the
    # bottom. Estimate the center using the union of the collision boxes
    # in the body frame. Normalized mesh-only assets use the body origin.
    bounds = []
    for geom in body.findall("geom"):
        if geom.get("group", "0") != "0" or geom.get("type") != "box":
            continue
        p = _vec(geom.get("pos", "0 0 0"), 3)
        r = _rotation(_vec(geom.get("quat", "1 0 0 0"), 4))
        half = np.abs(r) @ _vec(geom.get("size", ""), 3)
        bounds.append((p - half, p + half))
    if not bounds:
        return None
    lo, hi = zip(*bounds)
    return (np.min(lo, axis=0) + np.max(hi, axis=0)) / 2


@lru_cache(maxsize=16)
def _scene(xml):
    # Do not use fixed task defaults. Floor and tabletop cameras differ.
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("Invalid HDF5 model_file XML") from exc
    cameras = root.findall("./worldbody/camera[@name='agentview']")
    if len(cameras) != 1:
        raise ValueError("Expected one world-fixed agentview camera in HDF5 model_file")
    camera = cameras[0]
    if (camera.get("mode", "fixed") != "fixed"
            or camera.get("orthographic", "false") != "false"
            or camera.get("projection", "perspective") != "perspective"
            or any(k in camera.attrib for k in ("focal", "focalpixel", "principal", "principalpixel"))
            or root.find(".//default/camera") is not None):
        raise ValueError("Unsupported agentview camera configuration")
    pos = _vec(camera.get("pos", ""), 3)
    rot = _rotation(_vec(camera.get("quat", ""), 4))
    fovy = float(camera.get("fovy", "45"))  # MJCF camera fovy in degrees
    if not 0 < fovy < 180:
        raise ValueError("Invalid agentview fovy")
    offsets = {}
    for body in root.findall("./worldbody/body"):
        key = body.get("name", "")
        if key.endswith("_main"):
            offsets[key[:-5]] = _box_center(body)
    return pos, rot, fovy, offsets


def project_candidates(group, t, names):
    """Return (x, y) pixel centers in group['image'][t], in names order.

    Fail on missing or inconsistent data. Only ProjectionError is skippable.
    This function never needs action, prompt, outcome or future frame data.
    """
    if _text(group.file.attrs.get("image_transform", "")) != _IMAGE_TRANSFORM:
        raise ValueError("Unknown HDF5 image_transform for agentview projection")
    if "model_file" not in group.attrs:
        raise ValueError("Missing HDF5 model_file for agentview projection")
    if any(k not in group for k in ("image", "object_names", "label_evidence/object_positions")):
        raise ValueError("Missing HDF5 image, object_names or object_positions")
    shape = group["image"].shape
    if len(shape) != 4 or shape[1] != shape[2] or shape[1] <= 0 or shape[3] != 3:
        raise ValueError("Expected the collector's square RGB images")
    if not isinstance(t, (int, np.integer)) or not 0 <= t < shape[0]:
        raise ValueError("Invalid projection frame index")
    pos, rot, fovy, offsets = _scene(_text(group.attrs["model_file"]))
    objects = [_text(n) for n in group["object_names"][:]]
    names = list(names)
    if (len(objects) != len(set(objects)) or not names or len(set(names)) != len(names)
            or not set(names).issubset(objects)):
        raise ValueError("Missing or ambiguous HDF5 candidate identity")
    indices = [objects.index(n) for n in names]
    positions = group["label_evidence/object_positions"]
    if positions.shape != (shape[0], len(objects), 3):
        raise ValueError("HDF5 object_positions shape mismatch")
    xyz = np.asarray(positions[t], dtype=np.float64)[indices]
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid object position")
    quats = None
    for i, name in enumerate(names):
        offset = offsets.get(name)
        if offset is not None and np.any(offset):
            if quats is None:
                path = "label_evidence/object_quaternions_wxyz"
                if path not in group or group[path].shape != (shape[0], len(objects), 4):
                    raise ValueError("Missing or invalid HDF5 object_quaternions_wxyz")
                quats = group[path][t]
            xyz[i] += _rotation(quats[indices[i]]) @ offset

    # MuJoCo looks down local -Z with +Y up. The collector flips the
    # bottom-up OpenGL framebuffer on BOTH axes. Thus +X moves left and
    # +Y moves up in the saved image. The render and resize are square, so
    # no padding is applied and fovy can be evaluated at the final size.
    cam = (xyz - pos) @ rot
    if np.any(cam[:, 2] >= 0):
        raise ProjectionError("behind_camera")
    side = shape[1]
    focal = side / (2 * np.tan(np.deg2rad(fovy) / 2))
    pixels = (side - 1) / 2 + focal * cam[:, :2] / cam[:, 2:]
    if not np.isfinite(pixels).all() or np.any(pixels < -0.5) or np.any(pixels >= side - 0.5):
        raise ProjectionError("outside_frame")
    return [(float(x), float(y)) for x, y in pixels]
