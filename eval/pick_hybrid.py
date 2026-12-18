"""Route each explicit pick-vs-rival comparison before making any paid request."""

from collections import Counter
import math

import numpy as np

if __package__:
    from .pick_window_labels import _directional_evidence
else:
    from pick_window_labels import _directional_evidence


# A legacy label CLI must refuse hybrid plans, even if markers are disabled.
HYBRID_PLAN_VERSION = "hybrid_pick_plan_v1"


def hybrid_config(manifest):
    # Same length tolerance as the source index. Phase is relative to each
    # episode's initial reach, so different layouts need no object radii.
    return {"margin_m": manifest["config"]["directional"]["margin_m"], "near_ratio": 0.6}


def route_comparison(job, config):
    """Reuse V2's five-step evidence for exactly two targets, without lookahead."""
    picked = job["picked"]
    if (picked not in (job["a"], job["b"]) or job["a"] == job["b"]
            or not 0 < config["near_ratio"] < 1
            or not math.isfinite(config["margin_m"]) or config["margin_m"] <= 0):
        raise ValueError("Invalid hybrid comparison or thresholds")
    rival = job["b"] if picked == job["a"] else job["a"]
    names = [picked, rival]
    ctx = job["start_context"]
    initial = ctx["initial_distance_mm"]
    centers = np.asarray([ctx["relative_mm"][k] for k in names], dtype=float)
    delta = np.asarray(ctx["delta_mm"], dtype=float)
    if (centers.shape != (2, 3) or delta.shape != (3,) or not np.isfinite(centers).all()
            or not np.isfinite(delta).all() or not math.isfinite(initial) or initial < 0):
        raise ValueError("Invalid geometry for hybrid comparison")
    if initial == 0:
        return {"route": "skip", "phase": "undefined", "reason": "zero_initial_distance"}
    ratio = float(np.linalg.norm(centers[0])) / initial
    near = ratio <= config["near_ratio"]
    evidence, reason = _directional_evidence(
        np.zeros(3), delta / 1000., centers / 1000., names, picked, config["margin_m"])
    # Early conflict with the final pick is also worth independent review.
    # Never use a later pick alone to resolve a tie or flip an opponent.
    if not reason:
        route = "rule"
    elif near or reason == "insufficient_motion":
        route = "skip"
    else:
        route = "vlm"
    result = {"route": route, "phase": "near" if near else "early",
              "reason": reason or "directional_agreement", "distance_ratio": round(ratio, 6)}
    for key, output in (("target_progress", "target_gain_mm"),
                        ("projected_margin_m", "cosine_lead_mm"),
                        ("relative_progress_m", "gain_lead_mm")):
        if key in evidence:
            result[output] = round(1000. * evidence[key], 5)
    return result


def route_of(job):
    # Old, already paid plans never stored a routing decision.
    return job.get("geometry", {}).get("route", "vlm")


def budget(plan):
    """The all-VLM baseline assumes every retained job could be sent as is."""
    jobs = plan["jobs"]
    counts = Counter(map(route_of, jobs))
    modes = len(plan["modes"])
    return {"windows": len({j["window_id"] for j in jobs}), "comparisons": len(jobs),
            "rule": counts["rule"], "vlm": counts["vlm"], "skip": counts["skip"],
            "requests": counts["vlm"] * modes, "all_vlm_requests": len(jobs) * modes,
            "by_phase": dict(Counter(j["geometry"]["phase"] + "_" + route_of(j)
                                     for j in jobs if "geometry" in j))}
