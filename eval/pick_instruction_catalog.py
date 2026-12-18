"""Resolve pick instructions from recorded CF task metadata, without a simulator.

The set of physical competitors can be larger than the set of unambiguous
instructions. For relative locations, resolve the occupant of each reference
region from the BDDL initial state, including after object substitutions.
"""

from collections import Counter
import hashlib
import json
import re


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _read(group):
    spec = json.loads(_text(group.attrs["task_spec_json"]))
    conditions = spec["conditions"]
    fields = [c.split() for c in conditions]
    if len(fields) < 2 or any(len(f) != 3 for f in fields):
        raise ValueError("Expected multiple pick targets with a common destination; other relations are unsupported")
    destinations = {(predicate, destination) for predicate, _, destination in fields}
    basket = destinations == {("in", "basket_1_contain_region")}
    if not basket and destinations != {("on", "plate_1")}:
        raise ValueError("Expected basket or plate conditions; other relations are unsupported")
    ids = tuple(f[1] for f in fields)
    if len(set(ids)) != len(ids) or any(
            not re.fullmatch(r"[a-z][a-z0-9_]*_[0-9]+", x) or x in ("plate_1", "basket_1") for x in ids):
        raise ValueError("Invalid or duplicate pick target")
    if "following_condition" in spec and spec["following_condition"] not in conditions:
        raise ValueError("following_condition does not identify a candidate")
    return spec, ids, basket


def candidate_ids(group):
    """All candidate instances, including ones with no trustworthy prompt."""
    return _read(group)[1]


def _layout(group):
    text = _text(group.attrs.get("bddl_file_content", "")).lower()
    text = " ".join(re.sub(r";[^\n]*", "", text).split())
    # Ignore the language, obj_of_interest and goal. CF files can retain the
    # original goal even when the requested instance is different.
    regions = re.split(r"\(:(?:fixtures|objects|obj_of_interest|init|goal|language)\b",
                       text.partition("(:regions")[2], maxsplit=1)[0]
    init = text.partition("(:init")[2].partition("(:goal")[0]
    facts = sorted(tuple(s.split()) for s in re.findall(r"\(([^()]+)\)", init))
    return regions, facts


def scene_variant_id(group):
    """Keep Object IDs stable and distinguish substitutions of one Spatial layout."""
    scene = _text(group.attrs["scene_id"])
    _, ids, basket = _read(group)
    if basket:
        return scene
    payload = json.dumps([sorted(ids), _layout(group)]).encode("utf-8")
    return scene + "/layout_" + hashlib.sha256(payload).hexdigest()[:16]


_NAMES = {
    "cookies": "cookie box", "glazed_rim_porcelain_ramekin": "ramekin",
    "coke": "coke can", "cup": "cup", "beer": "beer", "apple": "apple", "banana": "banana",
    "plate": "plate",
}

# These region names describe layout slots. In an OOD scene the actual occupant
# of the box slot might be a beer, and the ramekin slot might contain a banana.
_TABLE_RELATIONS = {
    "main_table_between_plate_ramekin_region": ("between the {} and the {}", ("plate", "ramekin")),
    "main_table_next_to_ramekin_region": ("next to the {}", ("ramekin",)),
    "main_table_next_to_box_region": ("next to the {}", ("box",)),
    "main_table_next_to_plate_region": ("next to the {}", ("plate",)),
}

_BOWL_LOCATIONS = {
    ("on", "main_table_table_center"): ("from table center", "main_table"),
    ("on", "glazed_rim_porcelain_ramekin_1"): ("on the ramekin", "glazed_rim_porcelain_ramekin_1"),
    ("on", "cookies_1"): ("on the cookie box", "cookies_1"),
    ("on", "wooden_cabinet_1_top_side"): ("on the wooden cabinet", "wooden_cabinet_1"),
    ("in", "wooden_cabinet_1_top_region"): ("in the top drawer of the wooden cabinet", "wooden_cabinet_1"),
    ("on", "flat_stove_1_cook_region"): ("on the stove", "flat_stove_1"),
}


def _table_reference(slot, facts):
    region = "main_table_{}_region".format(slot)
    occupants = [obj for p, obj, place in facts if p == "on" and place == region]
    if len(occupants) != 1:
        return None
    kind = occupants[0].rsplit("_", 1)[0]
    if sum(obj.rsplit("_", 1)[0] == kind for _, obj, _ in facts) != 1:
        return None
    return _NAMES.get(kind)


def _bowl_description(name, facts):
    locations = [(p, place) for p, obj, place in facts if obj == name]
    if len(locations) != 1:
        return None
    predicate, region = locations[0]
    if predicate == "on" and region in _TABLE_RELATIONS:
        template, slots = _TABLE_RELATIONS[region]
        refs = [_table_reference(slot, facts) for slot in slots]
        return "black bowl " + template.format(*refs) if all(refs) else None
    if locations[0] not in _BOWL_LOCATIONS:
        return None
    phrase, reference = _BOWL_LOCATIONS[locations[0]]
    if reference != "main_table" and not any(obj == reference for _, obj, _ in facts):
        return None
    return "black bowl " + phrase


def catalog_for_episode(group, *, include_override=True):
    """Map only uniquely described candidates to prompts for the current scene."""
    spec, ids, basket = _read(group)
    kinds = {name: name.rsplit("_", 1)[0] for name in ids}
    counts = Counter(kinds.values())
    facts = [] if basket else [f for f in _layout(group)[1] if len(f) == 3 and f[0] in ("on", "in")]
    prompts = {}
    for name, kind in kinds.items():
        if basket:
            if counts[kind] == 1:
                prompts[name] = "pick up the {} and place it in the basket".format(kind.replace("_", " "))
            continue
        if kind == "akita_black_bowl":
            description = _bowl_description(name, facts)
        else:
            description = _NAMES.get(kind) if counts[kind] == 1 else None
        if description:
            prompts[name] = "pick up the {} and place it on the plate".format(description)
    # A repeated phrase in a custom layout cannot identify either instance.
    duplicates = Counter(prompts.values())
    prompts = {name: p for name, p in prompts.items() if duplicates[p] == 1}
    following = spec.get("following_condition", "").split()
    for target, key in ((following[1] if following else "", "original_prompt"),
                        (_text(group.attrs.get("requested_object_id", "")), "collection_prompt")):
        if key == "collection_prompt" and not include_override:
            continue
        prompt = _text(group.attrs.get(key, "")).strip()
        if not prompt or not target:
            continue
        if target not in kinds:
            raise ValueError("Requested target is not a candidate: {}".format(target))
        if duplicates[prompt] > 1:
            continue
        if kinds[target] == "akita_black_bowl":
            text = prompt.lower().rstrip(".")
            if (("ramekin" in text and "glazed_rim_porcelain_ramekin_1" not in kinds)
                    or ("cookie box" in text and "cookies_1" not in kinds)):
                continue
            if counts["akita_black_bowl"] > 1 and re.fullmatch(
                    r"pick(?: up)? (?:the )?(?:akita )?black bowl(?: and place .*)?", text):
                continue
        if any(other != target and p.lower() == prompt.lower() for other, p in prompts.items()):
            raise ValueError("One instruction refers to multiple instances: {}".format(prompt))
        # Overrides can add an explicit mapping but must not turn a canonical
        # instruction into a collection-dependent paraphrase.
        if key == "original_prompt" or target not in prompts:
            prompts[target] = prompt
    return prompts
