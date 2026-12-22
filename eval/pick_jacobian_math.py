"""Five-step controller Jacobians in mm per raw action unit, ordered by step then axis."""

import numpy as np


def _samples(deltas, shifts_mm):
    x = np.asarray(deltas, dtype=np.float64)
    y = np.asarray(shifts_mm, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 5 or x.shape[2] not in (2, 3) or y.shape != (len(x), x.shape[2]):
        raise ValueError("Expected deltas[N,5,D] and shifts_mm[N,D] with D=2 or 3")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite command perturbation or endpoint shift")
    return x, y


def fit_models(deltas, shifts_mm, *, ridge=0.0, max_condition=1e4):
    """Fit full, equal-step and weighted-step endpoint responses without intercepts.

    Each observation uses the actual positive command offset and (p+ - p-)/2
    in mm. All three fits minimize sum of squared errors + ridge * ||J||_F^2.
    """
    x, y = _samples(deltas, shifts_mm)
    if not np.isfinite(ridge) or ridge < 0 or not np.isfinite(max_condition) or max_condition < 1:
        raise ValueError("Expected finite ridge >= 0 and max_condition >= 1")
    n, steps, dim = x.shape
    flat = x.reshape(n, steps * dim)
    # Inspect the original design. Regularization must not hide unobserved directions.
    singular = np.linalg.svd(flat, compute_uv=False)
    rank = int(np.sum(singular > np.finfo(float).eps * max(flat.shape) * singular[0])) if n else 0
    if rank < flat.shape[1]:
        raise ValueError("Perturbation design rank {}/{}: collect more independent directions".format(
            rank, flat.shape[1]))
    condition = float(singular[0] / singular[-1])
    if not np.isfinite(condition) or condition > max_condition:
        raise ValueError("Perturbation condition number {:.6g} exceeds {}".format(condition, max_condition))

    def solve(design, response, copies):
        if ridge:
            # A tied coefficient occurs 'copies' times in the final matrix.
            columns = design.shape[1]
            design = np.vstack((design, np.sqrt(ridge * copies) * np.eye(columns)))
            response = np.concatenate((response, np.zeros((columns,) + response.shape[1:])))
        return np.linalg.lstsq(design, response, rcond=None)[0]

    # Stack all output axes to estimate one isotropic gain per step, or one overall.
    by_step = x.transpose(0, 2, 1).reshape(n * dim, steps)
    weights = solve(by_step, y.ravel(), dim)
    shared = solve(by_step.sum(axis=1, keepdims=True), y.ravel(), steps * dim)
    models = {
        "full": solve(flat, y, 1).T,
        "uniform": np.kron(np.repeat(shared, steps), np.eye(dim)),
        "weighted": np.kron(weights, np.eye(dim)),
    }
    if any(not np.isfinite(matrix).all() for matrix in models.values()):
        raise ValueError("Nonfinite fitted Jacobian")
    return models, {"rank": rank, "condition_number": condition, "count": n}


def evaluate(models, deltas, shifts_mm, *, min_motion_mm=1e-4):
    """Report vector RMSE on all rows and angles only for resolvable vectors."""
    x, y = _samples(deltas, shifts_mm)
    if not np.isfinite(min_motion_mm) or min_motion_mm < 0:
        raise ValueError("Expected finite min_motion_mm >= 0")
    n, steps, dim = x.shape
    flat = x.reshape(n, steps * dim)
    actual_norm = np.linalg.norm(y, axis=1)
    report = {}
    for name, matrix in models.items():
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (dim, steps * dim) or not np.isfinite(matrix).all():
            raise ValueError("Invalid Jacobian shape or values for " + name)
        predicted = flat @ matrix.T
        pred_norm = np.linalg.norm(predicted, axis=1)
        mask = (actual_norm > min_motion_mm) & (pred_norm > min_motion_mm)
        cosines = np.sum((y[mask] / actual_norm[mask, None]) *
                         (predicted[mask] / pred_norm[mask, None]), axis=1)
        cosines = np.clip(cosines, -1., 1.)
        angles = np.degrees(np.arccos(cosines))
        report[name] = {
            "count": n,
            "direction_count": len(angles),
            "rmse_mm": float(np.sqrt(np.sum((predicted - y) ** 2) / n)) if n else None,
            "mean_cosine": float(cosines.mean()) if len(angles) else None,
            "median_angle_deg": float(np.median(angles)) if len(angles) else None,
            "p90_angle_deg": float(np.percentile(angles, 90)) if len(angles) else None,
        }
    return report
