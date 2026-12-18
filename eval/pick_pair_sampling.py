"""Attach offline geometry to preference indices, never to Scorer inputs."""

from collections import Counter, defaultdict
import math


POLICY = "motion_priority_v1"
CLOSE_MM = 20.0


def _evidence(context, target):
    """Distance before the action, gain and projected travel along the target ray."""
    offset = context["relative_mm"][target]
    delta = context["delta_mm"]
    distance = math.hypot(*offset)
    gain = context["gain_mm"][target]
    if len(offset) != 3 or len(delta) != 3 or not all(map(math.isfinite, (*offset, *delta, gain))):
        raise ValueError("Invalid pair motion evidence")
    projection = sum(a * b for a, b in zip(offset, delta)) / distance if distance else None
    return distance, gain, projection


def _pair_evidence(left, right, margin_mm, compatible, near, confirmed_swap=False):
    """Compare the two *scored* inputs. For cross pairs the target is the same."""
    d_pos, g_pos, p_pos = left
    d_neg, g_neg, p_neg = right
    gap = d_neg - d_pos
    close = abs(gap) <= CLOSE_MM
    projected = None if p_pos is None or p_neg is None else p_pos - p_neg
    # A VLM vote directly compares these two rays only for a swap. There it
    # can confirm a small positive lead, never a tie or a turn the other way.
    supported = (compatible and projected is not None and g_pos >= margin_mm
                 and ((projected >= margin_mm and g_pos - g_neg >= margin_mm)
                      or (confirmed_swap and projected > 0 and g_pos > g_neg)))
    # An easy final approach or an unresolved geometry/VLM disagreement should
    # remain available, but should not get a boost from a misleading start.
    if not supported:
        tier = "weak"
    elif gap < 0:
        tier = "reversal"
    elif close:
        tier = "close"
    else:
        tier = "weak" if near else "standard"
    return {"tier": tier, "start_gap_mm": round(gap, 5), "close_start": close,
            "static_wrong": gap < 0, "motion_supported": supported, "near": near,
            "static_wrong_supported": gap < 0 and supported,
            "gain_lead_mm": round(g_pos - g_neg, 5),
            "projection_lead_mm": None if projected is None else round(projected, 5),
            "local_motion_agrees": compatible}


def attach_sampling(pairs, matches, plan):
    """Preserve every accepted pair and its loss weight, including both cross directions."""
    match_index = {m["match_id"]: m for m in matches}
    contexts, picked, comparisons = {}, {}, {}
    shared_launch = set()
    for j in plan["jobs"]:
        wid = j["window_id"]
        if contexts.setdefault(wid, j["start_context"]) != j["start_context"]:
            raise ValueError("Inconsistent geometry for " + wid)
        picked[wid] = j["picked"]
        rival = j["a"] if j["picked"] == j["b"] else j["b"]
        comparisons[wid, rival] = j
        if j["geometry"]["phase"] == "initial" and j["geometry"]["route"] != "rule":
            shared_launch.add(wid)
    margin = plan["hybrid"]["margin_m"] * 1000.
    counts = defaultdict(lambda: defaultdict(Counter))
    for pair in pairs:
        a, b = (match_index[pair[side + "_match_id"]] for side in ("positive", "negative"))
        i, j = a["window_id"], b["window_id"]
        target, other = a["scoring_object_id"], b["scoring_object_id"]
        if pair["pair_type"] == "instruction_swap":
            checks = [comparisons[i, other]]
        else:
            if target != other:
                raise ValueError("Cross-trajectory comparison must share an instruction")
            checks = [comparisons[i, picked[j]], comparisons[j, picked[i]]]
        # Never give an automatic difficulty bonus to a vote contradicting
        # the local movement toward its own winner, even on the opposite side.
        compatible = all(c["geometry"].get("gain_lead_mm", 0) > 0
                         and c["geometry"].get("cosine_lead_mm", 0) > 0 for c in checks)
        # A VLM vote on either individual window cannot establish the
        # movement difference between two trajectories.
        meta = _pair_evidence(_evidence(contexts[i], target), _evidence(contexts[j], other),
                              margin, compatible, any(c["geometry"]["phase"] == "near" for c in checks),
                              confirmed_swap=i == j and checks[0]["geometry"]["route"] == "vlm")
        # At launch, beating one distant object need not mean the arm has
        # separated from its other possible paths. Do not amplify that pair.
        meta["shared_launch"] = i in shared_launch or j in shared_launch
        if meta["shared_launch"]:
            meta["tier"] = "weak"
        pair["sampling"] = meta
        c = counts[pair["split"]][pair["pair_type"]]
        c["total"] += 1
        c[meta["tier"]] += 1
        for flag in ("close_start", "static_wrong", "motion_supported"):
            c["n_" + flag] += int(meta[flag])
    return {"policy": POLICY, "close_mm": CLOSE_MM, "motion_margin_mm": margin,
            "raw_counts": {split: dict(kinds) for split, kinds in counts.items()}}
