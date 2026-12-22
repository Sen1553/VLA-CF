"""Equal-budget J.T corrections and paired measurements of replayed endpoints."""

import numpy as np


ROLES = ("matched", "alternate")
METHODS = ("full", "weighted", "uniform", "reverse", "random")


class DirectionUnavailable(ValueError):
    """Skip the entire paired window when a direction cannot be executed."""


def _array(value, shape, name):
    x = np.asarray(value, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("Expected finite {} of shape {}".format(name, shape))
    return x


def _unit(x, reason):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm):
        raise ValueError("Nonfinite direction norm")
    if norm == 0:
        raise DirectionUnavailable(reason)
    return x / norm


def build_branches(actions, endpoint_m, goals_m, models, step_norm, xyz_limit, seed):
    """Backproject from the recorded endpoint to each goal frozen at query start.

    Each intervention has one L2 budget in raw command units across all five
    steps. Both goal conditions share the original and random trajectories.
    """
    original = _array(actions, (5, 7), "actions")
    endpoint = _array(endpoint_m, (3,), "endpoint_m")
    goals = _array(goals_m, (2, 3), "goals_m")
    if not 0 < step_norm <= xyz_limit <= 1:
        raise ValueError("Expected 0 < step_norm <= xyz_limit <= 1")
    if not {"full", "weighted", "uniform"}.issubset(models):
        raise ValueError("Missing Jacobian model")
    shape = np.shape(models["full"])
    if shape not in ((2, 10), (3, 15)):
        raise ValueError("Expected a 2x10 or 3x15 Jacobian")
    dim, width = shape
    matrices = {k: _array(models[k], shape, k) for k in ("full", "weighted", "uniform")}
    branches = {"original": original.copy()}
    random = np.random.default_rng(seed).normal(size=width)
    directions = {"random": _unit(random, "zero_projection")}
    for role, goal in zip(ROLES, goals):
        u = _unit(goal[:dim] - endpoint[:dim], "goal_at_endpoint")
        for method, jac in matrices.items():
            directions[method + "_" + role] = _unit(jac.T @ u, "zero_projection")
        directions["reverse_" + role] = -directions["full_" + role]
    for name, direction in directions.items():
        commands = original.copy()
        commands[:, :dim] += step_norm * direction.reshape(5, dim)
        branches[name] = commands
    # Clipping any one branch would change its direction and perturbation budget.
    if any(np.any(np.abs(a[:, :3]) > xyz_limit) for a in branches.values()):
        raise DirectionUnavailable("action_bounds")
    return branches


def score_endpoints(endpoints_m, goals_m, dim):
    """Measure actual corrections relative to the unmodified replay in XY or XYZ.

    Relative gain compares two goals under one command. Swapped gain compares
    two commands under one goal. All distances refer to fixed goal centers.
    """
    if dim not in (2, 3):
        raise ValueError("Expected dim 2 or 3")
    goals = _array(goals_m, (2, 3), "goals_m")[:, :dim]
    names = {"original", "random"} | {m + "_" + r for m in METHODS if m != "random" for r in ROLES}
    if set(endpoints_m) != names:
        raise ValueError("Incomplete or unexpected replay branches")
    ends = {k: _array(v, (3,), k)[:dim] for k, v in endpoints_m.items()}
    baseline = ends["original"]
    start_dist = np.linalg.norm(goals - baseline, axis=1)
    gains = {k: 1000 * (start_dist - np.linalg.norm(goals - v, axis=1)) for k, v in ends.items()}
    scores = {}
    for i, role in enumerate(ROLES):
        u = _unit(goals[i] - baseline, "goal_at_endpoint")
        scores[role] = {}
        for method in METHODS:
            name = "random" if method == "random" else method + "_" + role
            swapped = "random" if method == "random" else method + "_" + ROLES[1 - i]
            shift = ends[name] - baseline
            norm = np.linalg.norm(shift)
            gain = gains[name][i]
            scores[role][method] = dict(
                gain_mm=float(gain),
                relative_gain_mm=float(gain - gains[name][1 - i]),
                vs_swapped_mm=float(gain - gains[swapped][i]),
                cosine=float(np.clip(u @ (shift / norm), -1., 1.)) if norm else None,
            )
    return scores
