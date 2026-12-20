"""Bounded single-instruction steps in LIBERO action units. NumPy only."""

import hashlib

import numpy as np


def window_rng(seed, window_id):
    digest = hashlib.sha256(window_id.encode("utf-8")).digest()
    return np.random.default_rng([seed, int.from_bytes(digest[:8], "little")])


def perturbations(actions, matched, alternate, step_norm, xyz_limit, rng, *,
                  guidance_axes="xyz", guidance_steps=5):
    """Project before L2 normalization. Every branch still executes all five steps."""
    if guidance_axes not in ("xyz", "xy") or type(guidance_steps) is not int or not 1 <= guidance_steps <= 5:
        raise ValueError("Expected xy/xyz guidance on the first 1 to 5 control steps")
    if not 0 < step_norm <= xyz_limit <= 1:
        raise ValueError("Expected 0 < step_norm <= xyz_limit <= 1")
    original = np.asarray(actions, dtype=np.float64)
    if original.shape != (5, 7) or not np.isfinite(original).all():
        raise ValueError("Expected finite actions[5,7]")
    xyz = original[:, :3]
    if np.any(np.abs(xyz) > xyz_limit):
        raise ValueError("Recorded XYZ exceeds --xyz-limit. Check controller units and limits.")

    result = {"original": original.tolist()}
    # Project the same seeded draw for every ablation of this window.
    mask = np.zeros_like(xyz)
    mask[:guidance_steps, :len(guidance_axes)] = 1
    direction = rng.standard_normal(xyz.shape) * mask
    direction /= np.linalg.norm(direction)
    for key, gradient in (("matched", matched), ("alternate", alternate)):
        gradient = np.asarray(gradient, dtype=np.float64)
        if gradient.shape != xyz.shape or not np.isfinite(gradient).all():
            raise ValueError("Expected finite translation gradients[5,3]")
        gradient = gradient * mask
        norm = np.linalg.norm(gradient)
        command = original.copy()
        if norm > 1e-8:
            command[:, :3] = np.clip(xyz + gradient * (step_norm / norm), -xyz_limit, xyz_limit)
        result[key] = command.tolist()
        # Match the realized norm after clipping. Reflect at a bound to
        # preserve the random control's length without touching inactive axes.
        random = direction * np.linalg.norm(command[:, :3] - xyz)
        control = original.copy()
        control[:, :3] += np.where(np.abs(xyz + random) > xyz_limit, -random, random)
        result[key + "_random"] = control.tolist()
    return result
