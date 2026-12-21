"""Compare LIBERO-CF collections with paired initial states and query noise.

Pass one file per target in each arm. File order need not match.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import h5py

if __package__:
    from .collect_pick_data import SCHEMA_VERSION, _guidance_query_key
else:
    from collect_pick_data import SCHEMA_VERSION, _guidance_query_key


_RATES = ("correct_pick_rate", "wrong_object_rate", "no_pick_rate", "both_correct_rate", "all_correct_rate")


def _read(path, guided):
    with h5py.File(path, "r") as handle:
        attrs = handle.attrs
        if (attrs.get("schema_version") != SCHEMA_VERSION or attrs.get("run_status") != "complete"
                or not attrs.get("policy_rng_recorded") or not len(handle["data"])):
            raise ValueError(f"{path}: expected a complete paired-noise pick collection")
        server = json.loads(attrs["server_metadata_json"])
        strength = server.pop("guidance_strength", None)
        method = server.pop("guidance", None)
        if (type(strength) not in (int, float) or not math.isfinite(strength)
                or (strength <= 0 if guided else strength != 0)
                or (method not in ("direct_xy", "direct_xyz", "contrastive_xyz") if guided else method != "disabled")):
            raise ValueError(f"{path}: expected baseline strength 0 or positive guided strength in the correct arm")
        # Legacy XYZ reports lack all three fields. Keep the new fields in
        # server so baseline and guided runs must declare the same protocol.
        if method == "direct_xy" or any(k in server for k in (
                "guidance_axes", "guidance_normalization", "guidance_stop")):
            axes = server.get("guidance_axes")
            if (axes not in ("xy", "xyz") or (guided and method != "direct_" + axes)
                    or server.get("guidance_normalization") not in ("unit", "capped")
                    or server.get("guidance_stop") != "client_pick_complete_v1"):
                raise ValueError(f"{path}: inconsistent guidance axes, normalization or stop protocol")
        # Only the legacy contrastive service needs a fixed two-prompt catalog.
        prompts = server.get("guidance_prompts")
        if method == "contrastive_xyz" or prompts is not None:
            if not isinstance(prompts, dict) or len(prompts) != 2 or len(set(prompts.values())) != 2:
                raise ValueError(f"{path}: invalid contrastive prompt catalog")
        if (server.get("guidance_rng") != "per_query_v1" or type(server.get("seed")) is not int
                or server["seed"] < 0 or not re.fullmatch("[0-9a-f]{64}", server.get("scorer_sha256", ""))
                or not 0.1 <= server.get("guidance_max_time", 0) <= 1):
            raise ValueError(f"{path}: invalid paired server metadata")
        config = json.loads(attrs["config_json"])
        if config["replan_steps"] != 5 or len(config["task_ids"]) != 1:
            raise ValueError(f"{path}: paired guidance requires a single task with 5-step queries")
        # File locations, service ports and prompt overrides may differ.
        setup = {k: v for k, v in config.items() if k not in (
            "output_path", "host", "port", "save_video", "prompt_override", "requested_object_id",
            "init_state_ids", "init_state_start", "num_init_states", "stop_on_error")}
        setup.update(detector_version=attrs["detector_version"], suite=attrs["suite"],
                     policy_mode=attrs["policy_mode"], input_modality=attrs["input_modality"],
                     resolved_model=attrs["model_name"])
        init_ids = config["init_state_ids"] or range(config["init_state_start"],
                                                     config["init_state_start"] + config["num_init_states"])
        expected = {(i, r) for i in init_ids for r in range(config["repeats_per_init"])}
        target, prompt, episodes = None, None, {}
        for group in handle["data"].values():
            a = group.attrs
            if target is None:
                target, prompt = a["requested_object_id"], a["collection_prompt"]
                # An unrestricted service may be used in multiple scenes. Each
                # comparison still needs a single, shared physical scene.
                setup["scene_id"] = a["scene_id"]
                if server["scene_id"] not in (None, setup["scene_id"]):
                    raise ValueError(f"{path}: collection scene differs from server restriction")
                if (not target.strip() or not prompt.strip()
                        or (prompts is not None and prompts.get(target) != prompt)
                        or config.get("requested_object_id") not in (None, target)
                        or config.get("prompt_override") not in (None, prompt)):
                    raise ValueError(f"{path}: inconsistent target or collection prompt")
            key = (a["split_group_id"], int(a["repeat_id"]))
            label = int(a["init_state_id"]), key[1]
            digest = hashlib.sha256(group["source_init_state"][:].astype("<f8").tobytes()).hexdigest()
            if digest != a["init_state_sha256"] or key[0] != a["scene_id"] + "/" + digest:
                raise ValueError(f"{path}: inconsistent initial state in {group.name}")
            if (a["task_id"] != config["task_ids"][0] or a["scene_id"] != setup["scene_id"]
                    or a["env_seed"] != config["seed"]
                    or a["requested_object_id"] != target or a["collection_prompt"] != prompt
                    or key in episodes or label not in expected):
                raise ValueError(f"{path}: inconsistent scene, seed, repeat, prompt or duplicate episode")
            expected.remove(label)
            reason, picked = a["end_reason"], a["actual_picked_object_id"]
            valid = reason == "pick_complete"
            if (a["status"] != "complete" or valid != bool(a["pick_valid"]) or valid != bool(picked)
                    or a["pick_matches_prompt"] != (int(picked == target) if valid else -1)
                    or (not valid and reason not in ("invalid_initial", "no_pick_timeout",
                                                     "ambiguous_pick", "env_done_before_pick"))):
                raise ValueError(f"{path}: invalid episode outcome in {group.name}")
            queries = group["policy_queries"]
            steps = int(a["num_samples"])
            if (steps == 0) != (reason == "invalid_initial") or len(queries) != (steps + 4) // 5:
                raise ValueError(f"{path}: inconsistent query count in {group.name}")
            for i, name in enumerate(sorted(queries)):
                q = queries[name].attrs
                if (q["observation_index"] != i * 5 or q["executed_steps"] != min(5, steps - i * 5)
                        or q.get("guidance_query_key") != _guidance_query_key(group, i * 5)):
                    raise ValueError(f"{path}: unpaired query noise in {group.name}")
            context = (label[0], a["task_key"], a["bddl_sha256"], a["control_freq"],
                       json.loads(a["controller_config_json"]))
            episodes[key] = (context, reason, picked)
        if expected:
            raise ValueError(f"{path}: missing initial states or repeats")
        # Normalize an optional scene restriction to the effective scene.
        server["scene_id"] = setup["scene_id"]
        return server, setup, (method, strength), (target, prompt), episodes


def _rates(items):
    counts = Counter("no_pick" if not picked else "correct_pick" if picked == target else "wrong_object"
                     for target, (_, _, picked) in items)
    return {"episodes": len(items), **{k + "_rate": counts[k] / len(items)
                                      for k in ("correct_pick", "wrong_object", "no_pick")}}


def _summary(arm, method, strength):
    groups = next(iter(arm.values())).keys()
    items = [(target, row) for target, rows in arm.items() for row in rows.values()]
    result = dict(_rates(items), guidance=method, guidance_strength=strength,
                  initial_states=len({k[0] for k in groups}), prompt_groups=len(groups),
                  end_reasons=dict(Counter(r[1] for _, r in items)),
                  by_target={t: _rates([(t, row) for row in rows.values()]) for t, rows in arm.items()})
    if len(arm) >= 2:
        count = sum(all(rows[key][2] == target for target, rows in arm.items()) for key in groups)
        if len(arm) == 2:
            result.update(prompt_pairs=len(groups), both_correct=count, both_correct_rate=count / len(groups))
        else:
            result.update(all_correct=count, all_correct_rate=count / len(groups))
    return result


def compare(baseline, guided):
    """Pair each target by initial state and repeat, including unsuccessful attempts."""
    results, reference, contexts, baseline_prompts = {}, None, None, None
    for name, files in (("baseline", baseline), ("guided", guided)):
        arm, prompts, guidance = {}, {}, None
        for path in files:
            try:
                server, config, settings, (target, prompt), rows = _read(path, name == "guided")
            except KeyError as error:
                raise ValueError(f"{path}: missing paired collection metadata {error}") from error
            if reference is None:
                reference = server, config
                contexts = {key: row[0] for key, row in rows.items()}
            if reference != (server, config) or contexts != {key: row[0] for key, row in rows.items()}:
                raise ValueError(f"{path}: server, collection settings or paired initial states/repeats differ")
            if target in arm or prompt in prompts.values():
                raise ValueError(f"{path}: expected distinct targets and distinct prompts within each arm")
            if guidance is not None and guidance != settings:
                raise ValueError(f"{path}: inconsistent guidance method or strength")
            arm[target], prompts[target], guidance = rows, prompt, settings
        if not arm:
            raise ValueError(f"{name} requires at least one single-prompt file")
        if name == "baseline":
            baseline_prompts = prompts
        elif baseline_prompts != prompts:
            raise ValueError("Baseline and guided collections require matching targets and prompts")
        results[name] = _summary(arm, *guidance)
    delta = {k: round(100 * (results["guided"][k] - results["baseline"][k]), 8)
             for k in _RATES if k in results["baseline"]}
    return dict(results, schema="pick_guidance_comparison_v1", delta_pp=delta,
                prompts_by_target=baseline_prompts, server=reference[0], collection=reference[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "guided"):
        parser.add_argument("--" + name, nargs="+", type=Path, required=True, metavar="FILE")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(args.baseline, args.guided)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print("Episodes per arm: {episodes} | prompt groups: {prompt_groups} | initial states: {initial_states}"
          .format(**report["baseline"]))
    for key in report["delta_pp"]:
        print(f"{key}: {report['baseline'][key]:.2%} -> {report['guided'][key]:.2%} "
              f"({report['delta_pp'][key]:+.2f} pp)")


if __name__ == "__main__":
    main()
