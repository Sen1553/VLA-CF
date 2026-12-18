"""Compact presentation of existing metrics; no changes to metric definitions.

Training objective includes sampling, weak-label weights and score regularization.
Validation balanced loss is unweighted preference loss, averaged over nonempty
pair-type x target cells. These two losses are not directly comparable.
"""

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Real


_PAIR_FIELDS = ("pair_id", "pair_type", "scene_id", "target_object_id", "phase",
                "split_group_id", "trajectory_id")
_IDENTITY_FIELDS = ("checkpoint_sha256", "preferences_fingerprint", "pair_set_sha256")
_TYPE_ORDER = {"instruction_swap": 0, "cross_trajectory": 1, "same_context_action": 2}


def pair_fingerprint(records):
    """Portable SHA256 of pair identity/metadata, independent of model scores."""
    identities, seen = [], set()
    for record in records:
        identity = {}
        for name in _PAIR_FIELDS:
            value = record.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Pair fingerprint requires nonempty " + name)
            identity[name] = value
        if "task_key" in record:
            identity["task_key"] = record["task_key"]
        if identity["pair_id"] in seen:
            raise ValueError("Duplicate pair_id in fingerprint: " + identity["pair_id"])
        seen.add(identity["pair_id"])
        identities.append(identity)
    identities.sort(key=lambda row: row["pair_id"])
    payload = json.dumps(identities, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _metrics(result):
    if not isinstance(result, Mapping) or not isinstance(result.get("metrics"), Mapping):
        raise ValueError("Expected an evaluation result containing metrics")
    return result["metrics"]


def _number(value, name, probability=False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(name + " must be a finite number or null")
    value = float(value)
    if value < 0 or (probability and value > 1):
        raise ValueError(name + " is outside its valid range")
    return value


def _count(value):
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError("count must be a nonnegative integer")
    return value


def _mean(values):
    # Missing values do not become zero and do not silently drop a target.
    if not values or any(value is None for value in values):
        return None
    return math.fsum(value / len(values) for value in values)


def _cell_values(cells):
    nonempty = [row for row in cells if (_count(row.get("count")) or 0) > 0]
    accuracy = _mean([_number(row.get("pair_accuracy"), "pair_accuracy", True) for row in nonempty])
    loss = _mean([_number(row.get("mean_loss"), "mean_loss") for row in nonempty])
    return accuracy, loss


def _balanced(metrics):
    accuracy = _number(metrics.get("macro_type_target_accuracy"), "macro_type_target_accuracy", True)
    loss = _number(metrics.get("macro_type_target_loss"), "macro_type_target_loss")
    cells = [row for targets in metrics.get("by_type_target", {}).values() for row in targets.values()]
    derived_accuracy, derived_loss = _cell_values(cells)
    return (derived_accuracy if accuracy is None else accuracy,
            derived_loss if loss is None else loss)


def _by_type(metrics):
    results = {}
    raw_groups = metrics.get("by_pair_type", {})
    cells_by_type = metrics.get("by_type_target", {})
    for name in sorted(set(raw_groups) | set(cells_by_type), key=lambda item: (_TYPE_ORDER.get(item, 99), item)):
        cells = list(cells_by_type.get(name, {}).values())
        if cells:
            accuracy, loss = _cell_values(cells)
            counts = [_count(row.get("count")) for row in cells]
            count = None if any(value is None for value in counts) else sum(counts)
            averaging = "target-balanced"
        else:
            group = raw_groups[name]
            accuracy = _number(group.get("pair_accuracy"), "pair_accuracy", True)
            loss = _number(group.get("mean_loss"), "mean_loss")
            count, averaging = _count(group.get("count")), "raw"
        results[name] = (count, accuracy, loss, averaging)
    return results


def _accuracy(value):
    return "N/A" if value is None else "{:.2f}%".format(100 * value)


def _loss(value):
    return "N/A" if value is None else "{:.6f}".format(value)


def _table(headers, rows):
    values = [list(map(str, headers))] + [list(map(str, row)) for row in rows]
    widths = [max(len(row[index]) for row in values) for index in range(len(headers))]
    return ["  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip() for row in values]


def format_evaluation(result, details=False):
    """Show primary balanced metrics; verbose per-phase metrics are opt-in."""
    metrics = _metrics(result)
    accuracy, loss = _balanced(metrics)
    action_mode = result.get("action_mode", "unknown")
    ablated = metrics.get("ablate_actions")
    if action_mode == "none":
        inputs = "removed by trained observation-only model"
    elif ablated is True:
        inputs = "masked (normalized action values set to zero)"
    elif ablated is False:
        inputs = "recorded actions"
    else:
        inputs = "unknown (ablate_actions not recorded)"
    count = _count(metrics.get("count"))
    lines = ["Evaluation | split={} | checkpoint epoch={} | trained_mode={} | state_mode={}".format(
        metrics.get("split", "unknown"), result.get("checkpoint_epoch", "unknown"), action_mode,
        result.get("state_mode", "full")),
        "Action input: " + inputs,
        "Pairs: {} | balanced_acc={} | balanced_loss={}".format(
            "N/A" if count is None else count, _accuracy(accuracy), _loss(loss))]
    types = _by_type(metrics)
    if types:
        lines += [""] + _table(("Pair type", "Pairs", "Accuracy", "Loss", "Averaging"), [
            (name, "N/A" if n is None else n, _accuracy(acc), _loss(value), averaging)
            for name, (n, acc, value, averaging) in types.items()])
    if details and metrics.get("by_phase"):
        lines += ["", "Phase breakdown (raw pair averages):"] + _table(("Phase", "Pairs", "Accuracy", "Loss"), [
            (name, _count(row.get("count")), _accuracy(_number(row.get("pair_accuracy"), "pair_accuracy", True)),
             _loss(_number(row.get("mean_loss"), "mean_loss")))
            for name, row in sorted(metrics["by_phase"].items())])
    lines += ["", "balanced = equal weight for nonempty pair-type x target cells; pairs are not independent rollouts."]
    return "\n".join(lines)


def format_training_epoch(epoch, train_loss, metrics, improved, bad_epochs, patience):
    """Format optimization objective separately from balanced validation loss."""
    accuracy, loss = _balanced(metrics)
    objective = _number(train_loss, "train_objective")
    return ("Epoch {:03d} | train_objective={} | val_bal_acc={} | val_bal_loss={} | wait={}/{}{}".format(
        epoch, _loss(objective), _accuracy(accuracy), _loss(loss), bad_epochs, patience,
        " | BEST" if improved else ""))


def _identity_check(normal, ablated):
    first, second = _metrics(normal), _metrics(ablated)
    for result, metrics in ((normal, first), (ablated, second)):
        if result.get("action_mode") != "full":
            raise ValueError("Action masking comparison requires the same trained full-action model")
        if not isinstance(metrics.get("split"), str) or not metrics["split"]:
            raise ValueError("Evaluation split is missing")
        if type(result.get("checkpoint_epoch")) is not int or result["checkpoint_epoch"] < 0:
            raise ValueError("checkpoint_epoch must be recorded")
        if (_count(metrics.get("count")) or 0) < 1:
            raise ValueError("Cannot compare empty evaluations")
        if not isinstance(result.get("feature_cache_sha256"), str) or not result["feature_cache_sha256"]:
            raise ValueError("feature_cache_sha256 must be recorded")
    if first.get("ablate_actions") is not False or second.get("ablate_actions") is not True:
        raise ValueError("Expected normal ablate_actions=false and masked ablate_actions=true, in that order")
    for key, left, right in (("split", first["split"], second["split"]),
                             ("state_mode", normal.get("state_mode", "full"), ablated.get("state_mode", "full")),
                             ("count", first["count"], second["count"]),
                             ("checkpoint_epoch", normal["checkpoint_epoch"], ablated["checkpoint_epoch"]),
                             ("feature_cache_sha256", normal["feature_cache_sha256"], ablated["feature_cache_sha256"])):
        if left != right:
            raise ValueError("Comparison identity mismatch: " + key)
    missing = []
    for key in _IDENTITY_FIELDS:
        if (key in normal) != (key in ablated):
            raise ValueError("Comparison identity is incomplete on one side: " + key)
        if key not in normal:
            missing.append(key)
        elif (not isinstance(normal[key], str) or not normal[key]
              or not isinstance(ablated[key], str) or not ablated[key] or normal[key] != ablated[key]):
            raise ValueError("Comparison identity mismatch: " + key)
    # Older outputs lack pair fingerprints: at least reject incompatible group counts.
    for field in ("by_pair_type", "by_phase", "by_type_target", "by_task"):
        def counts(groups):
            if field == "by_type_target":
                return {kind: {target: _count(row.get("count")) for target, row in targets.items()}
                        for kind, targets in groups.items()}
            return {kind: _count(row.get("count")) for kind, row in groups.items()}
        if counts(first.get(field, {})) != counts(second.get(field, {})):
            raise ValueError("Comparison group counts differ: " + field)
    return missing


def _comparison_row(name, full, masked):
    accuracy, loss = full
    masked_accuracy, masked_loss = masked
    accuracy_delta = ("N/A" if accuracy is None or masked_accuracy is None
                      else "{:+.2f} pp".format((accuracy - masked_accuracy) * 100))
    loss_delta = ("N/A" if loss is None or masked_loss is None
                  else "{:+.6f}".format(loss - masked_loss))
    return (name, _accuracy(accuracy), _accuracy(masked_accuracy), accuracy_delta,
            _loss(loss), _loss(masked_loss), loss_delta)


def format_comparison(normal, ablated):
    """Compare matched full/masked evaluations without loading a model.

    Both deltas are full minus masked. A positive loss delta means masking
    reduced loss. Old results are accepted with an explicit provenance limit.
    """
    missing = _identity_check(normal, ablated)
    first, second = _metrics(normal), _metrics(ablated)
    full, masked = _balanced(first), _balanced(second)
    lines = ["Action masking comparison | split={} | checkpoint epoch={} | pairs={} | state_mode={}".format(
        first["split"], normal["checkpoint_epoch"], first["count"], normal.get("state_mode", "full"))]
    if missing:
        lines.append("Identity check LIMITED: legacy metadata agrees; same checkpoint file/pair set cannot be fully verified.")
    else:
        lines.append("Identity checked: same checkpoint, preference indices, pair set and feature cache.")
    rows = [_comparison_row("Overall (balanced)", full, masked)]
    first_types, second_types = _by_type(first), _by_type(second)
    for name in first_types:
        left, right = first_types[name], second_types.get(name)
        if right is None or left[3] != right[3]:
            raise ValueError("Comparison pair-type averaging differs: " + name)
        label = name if left[3] == "target-balanced" else name + " (raw)"
        rows.append(_comparison_row(label, left[1:3], right[1:3]))
    for task, left in first.get("by_task", {}).items():
        right = second["by_task"][task]
        rows.append(_comparison_row(task + " (raw)", (left["pair_accuracy"], left["mean_loss"]),
                                    (right["pair_accuracy"], right["mean_loss"])))
    lines += [""] + _table(("Metric group", "Full acc", "Masked acc", "Acc delta", "Full loss", "Masked loss", "Loss delta"), rows)
    lines += ["", "Deltas = full - masked. Acc delta is in percentage points; positive loss delta means masking lowered loss."]
    if full[0] is None or masked[0] is None or full[1] is None or masked[1] is None:
        conclusion = "Balanced metrics are incomplete; no action-contribution conclusion is available."
    elif full[0] == masked[0] and full[1] >= masked[1]:
        conclusion = "Masking did not reduce balanced accuracy, and its loss is no higher: these metrics show no positive action contribution."
    elif full[0] == masked[0]:
        conclusion = "Accuracy is unchanged, but masking increased loss: score/loss sensitivity without an accuracy gain."
    elif full[0] > masked[0]:
        conclusion = "Masking reduced balanced accuracy: the model is sensitive to action inputs on these pairs."
    else:
        conclusion = "Masking improved balanced accuracy: these results show no accuracy benefit from recorded actions."
    lines += [conclusion, "Input masking is a perturbation diagnostic, not proof of useful action gradients or online grasping gains."]
    return "\n".join(lines)
