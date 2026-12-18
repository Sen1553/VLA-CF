"""Unweighted pair metrics with explicit target/context macro aggregation.

Only standard-library modules are needed; callers convert model outputs to real
scalars before invoking this module. Metadata describes the *positive* window.
These metrics evaluate the supplied preference labels, not robot task success.
"""

from collections import defaultdict
from collections.abc import Mapping
import math
from numbers import Real


_IDENTIFIERS = (
    "pair_id", "pair_type", "scene_id", "target_object_id", "phase",
    "split_group_id", "trajectory_id",
)


def _score(value, field, pair_id):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Pair {!r}: {} must be a finite real scalar".format(pair_id, field))
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Pair {!r}: {} must be a finite real scalar".format(pair_id, field)) from exc
    if not math.isfinite(result):
        raise ValueError("Pair {!r}: {} must be finite".format(pair_id, field))
    return result


def _mean(values):
    if not values:
        return None
    # Divide before adding so averaging large finite losses does not overflow
    # just because their unnormalized sum would exceed the float range.
    count = len(values)
    return math.fsum(value / count for value in values)


def _summary(values):
    """Summarize (accuracy credit, margin, preference loss) triples."""
    return {
        "count": len(values),
        "pair_accuracy": _mean([value[0] for value in values]),
        "mean_margin": _mean([value[1] for value in values]),
        "mean_loss": _mean([value[2] for value in values]),
        "tie_count": sum(value[1] == 0.0 for value in values),
    }


def _summaries(groups):
    return {key: _summary(groups[key]) for key in sorted(groups)}


def aggregate_pair_metrics(records):
    """Aggregate an iterable of scored pair mappings into a JSON-ready dict.

    Required fields are ``pair_id``, ``pair_type``, ``scene_id``,
    ``target_object_id``, ``phase``, ``split_group_id``, ``trajectory_id``,
    ``positive_score`` and ``negative_score``. Identifier fields must be nonempty
    strings. IDs must be unique within the call. Scores must be finite real
    scalars; an unrepresentable score difference is rejected as well.

    Margin = positive_score - negative_score. An exactly zero margin receives
    accuracy credit 0.5; positive/negative margins receive 1/0. Loss is the stable
    computation of softplus(-margin). No confidence/sample weights are applied.

    ``macro_target_accuracy`` equally averages nonempty target groups.
    ``macro_type_target_accuracy`` equally averages nonempty (pair_type, target)
    cells, rather than weighting them by their pair counts. Missing cells are
    omitted, not assigned zero or an assumed accuracy. ``macro_initial_state_accuracy``
    equally averages nonempty (scene_id, split_group_id) groups, using the positive
    window's metadata. It is descriptive; a pair can also reference another
    initial state on its negative side.

    The corresponding grouped summaries are returned in ``by_pair_type``,
    ``by_target``, ``by_phase``, ``by_type_target`` (type -> target), and
    ``by_initial_state`` (scene -> group). Empty input returns count/tie_count 0,
    metric values None, and empty grouping dictionaries. Input is not mutated.
    """
    values, seen = [], set()
    by_task = defaultdict(list)
    by_type, by_target, by_phase = defaultdict(list), defaultdict(list), defaultdict(list)
    by_type_target, by_initial_state = defaultdict(list), defaultdict(list)
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError("Pair record {} must be a mapping".format(index))
        for field in _IDENTIFIERS + ("positive_score", "negative_score"):
            if field not in row:
                raise ValueError("Pair record {} is missing {}".format(index, field))
        for field in _IDENTIFIERS:
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError("Pair record {}: {} must be a nonempty string".format(index, field))
        pair_id = row["pair_id"]
        if pair_id in seen:
            raise ValueError("Duplicate pair_id: {!r}".format(pair_id))
        seen.add(pair_id)
        positive = _score(row["positive_score"], "positive_score", pair_id)
        negative = _score(row["negative_score"], "negative_score", pair_id)
        margin = positive - negative
        if not math.isfinite(margin):
            raise ValueError("Pair {!r}: positive_score - negative_score is not finite".format(pair_id))
        credit = 1.0 if margin > 0.0 else 0.0 if margin < 0.0 else 0.5
        loss = max(-margin, 0.0) + math.log1p(math.exp(-abs(margin)))
        value = (credit, margin, loss)
        values.append(value)
        by_type[row["pair_type"]].append(value)
        target = row["target_object_id"]
        if "task_key" in row:
            # The same instance ID can denote different bowls in two layouts.
            task = row["task_key"]
            if not isinstance(task, str) or not task.strip():
                raise ValueError("Expected nonempty task_key")
            target = task + "::" + target
            by_task[task].append(value)
        by_target[target].append(value)
        by_phase[row["phase"]].append(value)
        by_type_target[(row["pair_type"], target)].append(value)
        by_initial_state[(row["scene_id"], row["split_group_id"])].append(value)

    type_summaries = _summaries(by_type)
    target_summaries = _summaries(by_target)
    phase_summaries = _summaries(by_phase)
    cell_summaries = _summaries(by_type_target)
    initial_summaries = _summaries(by_initial_state)
    nested_cells, nested_initials = {}, {}
    for (pair_type, target), summary in cell_summaries.items():
        nested_cells.setdefault(pair_type, {})[target] = summary
    for (scene, group), summary in initial_summaries.items():
        nested_initials.setdefault(scene, {})[group] = summary
    result = _summary(values)
    result.update({
        "macro_target_accuracy": _mean([summary["pair_accuracy"] for summary in target_summaries.values()]),
        "macro_type_target_accuracy": _mean([summary["pair_accuracy"] for summary in cell_summaries.values()]),
        "macro_initial_state_accuracy": _mean([summary["pair_accuracy"] for summary in initial_summaries.values()]),
        "by_pair_type": type_summaries,
        "by_task": _summaries(by_task),
        "by_target": target_summaries,
        "by_phase": phase_summaries,
        "by_type_target": nested_cells,
        "by_initial_state": nested_initials,
    })
    return result
