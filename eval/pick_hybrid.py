"""Route each explicit pick-vs-rival comparison before making any paid request."""

from collections import Counter, defaultdict
import math

import numpy as np

if __package__:
    from .pick_window_labels import _directional_evidence
    from .pick_pair_sampling import CLOSE_MM
else:
    from pick_window_labels import _directional_evidence
    from pick_pair_sampling import CLOSE_MM


# A legacy label CLI must refuse hybrid plans, even if markers are disabled.
LEGACY_HYBRID_VERSION = "hybrid_pick_plan_v1"
V2_HYBRID_VERSION = "hybrid_pick_plan_v2"
HYBRID_PLAN_VERSION = "hybrid_pick_plan_v3"


def hybrid_config(manifest, version=HYBRID_PLAN_VERSION, *, early_limit=1):
    return routing_config(manifest["config"]["directional"]["margin_m"], version, early_limit=early_limit)


def routing_config(margin, version, *, early_limit=1):
    if type(early_limit) is not int or early_limit < 1:
        raise ValueError("Expected a positive integer for --early-limit")
    if early_limit != 1 and version != HYBRID_PLAN_VERSION:
        raise ValueError("--early-limit requires --routing hybrid (v3)")
    # Same length tolerance as the source index. Phase is relative to each
    # episode's initial reach, so different layouts need no object radii.
    config = {"margin_m": margin, "near_ratio": 0.6}
    if version in (V2_HYBRID_VERSION, HYBRID_PLAN_VERSION):
        config.update(initial_ratio=0.95)
        if version == HYBRID_PLAN_VERSION:
            config.update(early_ratio=0.8, close_mm=CLOSE_MM)
            # Preserve the exact configuration and cache signatures of existing 1+1 plans.
            if early_limit != 1:
                config["early_limit"] = early_limit
    elif version != LEGACY_HYBRID_VERSION:
        raise ValueError("Unknown hybrid plan version")
    return config


def route_comparison(job, config):
    """Single comparison before the per-trajectory review selection in route_plan."""
    picked = job["picked"]
    if (picked not in (job["a"], job["b"]) or job["a"] == job["b"]
            or not 0 < config["near_ratio"] < 1
            or ("initial_ratio" in config and not config["near_ratio"] < config["initial_ratio"] <= 1)
            or ("early_ratio" in config and not config["near_ratio"] < config["early_ratio"] < config["initial_ratio"])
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
    # Plans without an initial_ratio retain the original v1 routing and hashes.
    phase = "near" if near else "early"
    if "initial_ratio" in config and ratio >= config["initial_ratio"]:
        phase = "initial"
    elif "early_ratio" in config and not near and ratio < config["early_ratio"]:
        phase = "middle"
    # V3 starts with a local decision, then explicitly nominates reviews.
    # Historical jobs retain their old routing and signed fields.
    route = "rule" if not reason else "skip"
    if ("early_ratio" not in config and phase == "early"
            and reason and reason != "insufficient_motion"):
        route = "vlm"
        if "initial_ratio" in config:
            # A decisive turn toward the rival contradicts the eventual pick.
            # Do not ask the VLM to rescue this window or auto-flip its label.
            _, rival_reason = _directional_evidence(
                np.zeros(3), delta / 1000., centers / 1000., names, rival, config["margin_m"])
            if not rival_reason:
                route = "skip"
    result = {"route": route, "phase": phase,
              "reason": reason or "directional_agreement", "distance_ratio": round(ratio, 6)}
    if route == "skip" and "initial_ratio" in config:
        if reason == "insufficient_motion" or (reason == "undefined_object_direction" and "early_ratio" in config):
            result["skip_reason"] = reason
        elif near:
            result["skip_reason"] = "near_unresolved"
        elif phase == "initial":
            result["skip_reason"] = "initial_unresolved"
        else:
            result["skip_reason"] = "clear_rival_motion"
    for key, output in (("target_progress", "target_gain_mm"),
                        ("projected_margin_m", "cosine_lead_mm"),
                        ("relative_progress_m", "gain_lead_mm")):
        if key in evidence:
            result[output] = round(1000. * evidence[key], 5)
    if ("early_ratio" in config and phase != "initial"
            and reason not in ("insufficient_motion", "undefined_object_direction")):
        _review_candidate(result, centers, delta, names, config)
    return result


def _review_candidate(result, centers, delta, names, config):
    """Use horizontal evidence to detect potentially misleading 3-D descents."""
    margin = config["margin_m"]
    gap = float(np.linalg.norm(centers[1]) - np.linalg.norm(centers[0]))
    result["start_gap_mm"] = round(gap, 5)

    def evidence(dim, target):
        return _directional_evidence(np.zeros(dim), delta[:dim] / 1000.,
                                     centers[:, :dim] / 1000., names, target, margin)

    clear = result["route"] == "rule"
    rival_clear = not clear and not evidence(3, names[1])[1]
    xy, xy_reason = evidence(2, names[0])
    xy_rival = bool(xy_reason) and not evidence(2, names[1])[1]
    result["xyz_preference"] = "picked" if clear else "rival" if rival_clear else "uncertain"
    result["xy_preference"] = "picked" if not xy_reason else "rival" if xy_rival else "uncertain"
    if "relative_progress_m" in xy:
        result["xy_gain_lead_mm"] = round(1000. * xy["relative_progress_m"], 5)

    # A rival winning in 3-D may be a taller or stacked object. Reopen
    # that comparison if the arm actually aligns with the pick in XY.
    if (rival_clear and not xy_reason) or (clear and xy_rival and abs(gap) <= config["close_mm"]):
        review = "xy_xyz_conflict"
    elif not clear and not rival_clear:
        review = "ambiguous_motion"
    elif result["phase"] == "early" and clear and gap <= config["close_mm"]:
        review = "early_static_reversal" if gap < 0 else "early_close"
    else:
        return
    result.update(route="vlm", review_reason=review)
    result.pop("skip_reason", None)


def route_plan(jobs, config):
    """Cap early comparisons per rollout, with one shared middle/near slot."""
    decisions = [route_comparison(job, config) for job in jobs]
    if "early_ratio" not in config:
        return decisions
    priority = {"xy_xyz_conflict": 0, "ambiguous_motion": 1,
                "early_static_reversal": 2, "early_close": 3}
    candidates = defaultdict(list)
    for i, (job, g) in enumerate(zip(jobs, decisions)):
        if g["route"] != "vlm" or not job.get("pilot_review_window", True):
            continue
        episode, sep, query = job["window_id"].rpartition(":q")
        if not sep or not episode or not query.isdecimal():
            raise ValueError("Expected a source:trajectory:qN window ID")
        key = (job["task"], job["split"], episode, g["phase"] == "early")
        # No dependence on display order, API votes, or other episodes.
        rank = (priority[g["review_reason"]], abs(g["start_gap_mm"]), int(query),
                tuple(sorted((job["a"], job["b"]))))
        candidates[key].append((rank, i))
    chosen = set()
    for (_, _, _, early), ranked in candidates.items():
        limit = config.get("early_limit", 1) if early else 1
        chosen.update(i for _, i in sorted(ranked)[:limit])
    for i, g in enumerate(decisions):
        if g["route"] != "vlm" or i in chosen:
            continue
        # A corroborating check on a clear early rule is optional. Unresolved
        # comparisons never inherit the vote of another frame or opponent.
        if g["review_reason"] in ("early_close", "early_static_reversal"):
            g["route"] = "rule"
        else:
            g.update(route="skip", skip_reason="other_comparison_selected")
    return decisions


def route_of(job):
    # Old, already paid plans never stored a routing decision.
    return job.get("geometry", {}).get("route", "vlm")


def budget(plan):
    """The all-VLM baseline assumes every retained job could be sent as is."""
    jobs = plan["jobs"]
    counts = Counter(map(route_of, jobs))
    modes = len(plan["modes"])
    extra = {}
    if plan["version"] in (V2_HYBRID_VERSION, HYBRID_PLAN_VERSION):
        extra["skip_reasons"] = dict(Counter(j["geometry"].get("skip_reason", j["geometry"]["reason"])
                                             for j in jobs if route_of(j) == "skip"))
        extra["vlm_windows"] = len({j["window_id"] for j in jobs if route_of(j) == "vlm"})
    if plan["version"] == HYBRID_PLAN_VERSION:
        extra["vlm_reasons"] = dict(Counter(j["geometry"]["review_reason"]
                                            for j in jobs if route_of(j) == "vlm"))
    return {**extra, "windows": len({j["window_id"] for j in jobs}), "comparisons": len(jobs),
            "rule": counts["rule"], "vlm": counts["vlm"], "skip": counts["skip"],
            "requests": counts["vlm"] * modes, "all_vlm_requests": len(jobs) * modes,
            "by_phase": dict(Counter(j["geometry"]["phase"] + "_" + route_of(j)
                                     for j in jobs if "geometry" in j))}
