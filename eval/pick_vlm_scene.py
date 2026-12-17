"""Build a blind, order-independent scene inventory for the pick judge."""

from collections import Counter
from pathlib import Path
import re


_NAMES = {
    "akita_black_bowl": "black bowl", "cookies": "cookie box",
    "glazed_rim_porcelain_ramekin": "ramekin", "coke": "coke can",
    "bbq_sauce": "BBQ sauce",
}


def _declarations(text, section):
    # Parse only typed declarations. Region names can refer to assets replaced
    # in an OOD task. Goals, language, and objects of interest must stay local.
    blocks = re.findall(r"\(\s*:" + section + r"\b([^()]*)\)", text)
    if len(blocks) > 1:
        raise ValueError("Duplicate BDDL section " + section)
    if not blocks:
        return {}
    result, pending = {}, []
    tokens = iter(blocks[0].split())
    for word in tokens:
        if word != "-":
            pending.append(word)
            continue
        kind = next(tokens, "")
        if not pending or not re.fullmatch(r"[a-z][a-z0-9_]*", kind):
            raise ValueError("Malformed BDDL declaration in " + section)
        for name in pending:
            if name in result or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError("Invalid or duplicate instance in " + section)
            result[name] = kind
        pending.clear()
    if pending:
        raise ValueError("Untyped instance in " + section)
    return result


def _counts(kinds):
    names = [_NAMES.get(kind, kind.replace("_", " ")) for kind in kinds]
    return dict(sorted(Counter(names).items(), key=lambda item: item[0].lower()))


def scene_inventory(names, bddl, *, from_review=False):
    """Use recorded instances and supplement them with declared fixed fixtures.

    HTML only records possible pick targets. Its names must be a subset of
    the local task's objects, unlike a full HDF5 object_names table.
    """
    names = list(names)
    if (not names or len(names) != len(set(names))
            or any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in names)):
        raise ValueError("Expected unique scene instance names")
    text = re.sub(r";[^\n]*", "", bddl.lower())
    objects = _declarations(text, "objects")
    fixtures = _declarations(text, "fixtures")
    if not text.strip() and not from_review:
        # Older recordings may only contain the simulator's instance table.
        objects = {name: re.sub(r"_\d+$", "", name) for name in names}
    if (not set(names).issubset(objects) or (not from_review and set(names) != set(objects))
            or set(objects).intersection(fixtures)):
        raise ValueError("BDDL object declarations disagree with recorded scene instances")
    return {"objects": _counts(objects.values()), "fixtures": _counts(fixtures.values())}


def review_inventory(task, names):
    """Resolve a trusted repository BDDL file, never a path supplied by HTML."""
    if not re.fullmatch(r"libero_cf_[a-z0-9_]+/[a-z0-9_-]+\.bddl", task):
        raise ValueError("Review lacks a LIBERO-CF task key. Use the original HDF5.")
    root = (Path(__file__).resolve().parent.parent / "libero/libero/bddl_files").resolve()
    path = (root / task).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError("No matching local BDDL for review. Use the original HDF5.")
    return scene_inventory(names, path.read_text(encoding="utf-8"), from_review=True)


def inventory_text(inventory):
    """Only human-readable names and counts are allowed into the prompt."""
    if not isinstance(inventory, dict) or set(inventory) != {"objects", "fixtures"} or not inventory["objects"]:
        raise ValueError("Invalid scene inventory")
    lines = ["LIBERO scene inventory (counts). Some items may be occluded or outside the camera view."]
    for key, title in (("objects", "Objects"), ("fixtures", "Fixed scene elements")):
        counts = inventory[key]
        if not isinstance(counts, dict) or any(
            not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 ]*", name)
            or type(n) is not int or n < 1 for name, n in counts.items()
        ):
            raise ValueError("Invalid scene item or count")
        if counts:
            lines.append(title + ": " + ", ".join("{} x {}".format(name, counts[name])
                                                     for name in sorted(counts, key=str.lower)) + ".")
    return "\n".join(lines)
