"""Resolve the three fixed-window prompts for each of the CF19 development tasks."""

import json
from types import SimpleNamespace

from eval import cf19_online as cf
from eval.pick_instruction_catalog import _layout, catalog_for_episode


# Choose the third candidate before looking at scores. Spatial10 and Spatial15
# share the same three objects. In OOD15 the banana occupies the ramekin slot.
_THIRD = {
    "object02": "tomato_sauce_1",
    "ood10": "glazed_rim_porcelain_ramekin_1",
    "ood15": "akita_black_bowl_2",
    "spatial10": "glazed_rim_porcelain_ramekin_1",
    "spatial15": "akita_black_bowl_2",
}
DEV_TASKS = tuple(_THIRD)


def candidates(task, spec):
    """Return lists of IDs and prompts in requested, source, competitor order."""
    if task not in _THIRD or spec["role"] != "online_dev":
        raise ValueError("Fixed-window prompts are restricted to CF19 online development tasks")
    suite = "libero_cf_" + task[:-2]
    if (spec["suite"] != suite or spec["tid"] != int(task[-2:]) - 1
            or not spec["task_key"].startswith(suite + "/" + task[-2:] + "-")):
        raise ValueError("Task and CF19 catalog entry disagree for " + task)
    metadata = spec["spec"]
    original = metadata["original_training"]
    ids = [spec["target"], original["condition"].split()[1], _THIRD[task]]
    text = (cf.LIB / "bddl_files" / spec["task_key"]).read_text(encoding="utf-8")
    # Use the training catalog's instance and relation resolver. BDDL :language
    # and :goal may describe the original instruction, notably in Spatial15.
    group = SimpleNamespace(attrs=dict(task_spec_json=json.dumps(metadata), bddl_file_content=text))
    phrases = catalog_for_episode(group, include_override=False)
    present = {f[1] for f in _layout(group)[1] if len(f) == 3 and f[0] in ("on", "in")}
    if (len(set(ids)) != 3 or not set(ids).issubset(present)
            or any(obj not in phrases for obj in ids)):
        raise ValueError("Expected three distinct, uniquely described scene objects for " + task)
    prompts = [phrases[obj] for obj in ids]
    if (metadata["following_condition"].split()[1] != ids[0] or prompts[0] != spec["prompt"]
            or prompts[1] != original["task"].replace("_", " ") or len(set(prompts)) != 3):
        raise ValueError("Resolved prompt differs from the CF19 requested or source instruction for " + task)
    return ids, prompts
