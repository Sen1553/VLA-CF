"""Replay the short controller windows exported by pick_scorer.gradient_diagnostics.

Run in the LIBERO-CF collection environment. No JAX, policy server or new
grasp labels are required. --validate-only does not import the simulator.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np

if not __package__:  # Support python eval/replay_pick_guidance.py from the repo.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.collect_pick_data import DUMMY_ACTION, SCHEMA_VERSION, _controller_config_json
from eval.pick_action_windows import load_window
from eval.pick_preference_dataset import PreferenceDataset
from pick_scorer.common import file_sha256, preference_fingerprint, read_jsonl
from pick_scorer.data import PairIndex


V1 = "pick_gradient_replay_v1"
V2 = "pick_gradient_replay_v2"
BRANCHES = ("original", "target", "distractor", "contrastive", "reverse", "random")
DIRECT_BRANCHES = ("original", "matched", "alternate", "matched_random", "alternate_random")
SCHEMAS = {V1: BRANCHES, V2: DIRECT_BRANCHES}
IDENTITY = ("pair_id", "source_id", "trajectory_id", "window_id", "window_start", "phase",
            "split_group_id", "target_object_id", "distractor_object_id")


class ReplayMismatch(Exception):
    """The simulator could not reproduce this recorded history or horizon."""


def _guidance_mode(row):
    """Legacy plans perturbed XYZ over all five controller steps."""
    if "guidance_axes" not in row and "guidance_steps" not in row:
        return "xyz", 5
    if row["schema"] != V2:
        raise ValueError("Only v2 replay plans support guidance_axes and guidance_steps")
    axes, steps = row.get("guidance_axes"), row.get("guidance_steps")
    if axes not in ("xy", "xyz") or type(steps) is not int or not 1 <= steps <= 5:
        raise ValueError("Expected both guidance_axes (xy or xyz) and guidance_steps (integer 1 to 5)")
    return axes, steps


def _commands(row, recorded):
    """Check the matched control and preserve full precision outside the perturbation."""
    radius, limit = row["step_norm"], row["xyz_limit"]
    if not 0 < radius <= limit <= 1:
        raise ValueError("Expected 0 < step_norm <= xyz_limit <= 1")
    branches = SCHEMAS[row["schema"]]
    if set(row.get("actions", {})) != set(branches):
        raise ValueError("Replay actions disagree with the declared schema")
    actions = np.asarray([row["actions"][name] for name in branches], dtype=float)
    if actions.shape != (len(branches), 5, 7) or not np.isfinite(actions).all():
        raise ValueError("Every replay branch requires finite actions[5,7]")
    # Export uses the float32 feature cache. Baseline replay uses recorded float64.
    if not np.array_equal(actions[0], recorded.astype(np.float32)):
        raise ValueError("Replay original differs from the recorded query")
    if (np.abs(actions[:, :, :3]) > limit + 1e-8).any():
        raise ValueError("Only bounded XYZ perturbations are allowed")
    deltas = actions - actions[0]
    axes, steps = _guidance_mode(row)
    # Guided and random branches must share the same support. All five
    # actions still execute so every variant has an identical horizon.
    if np.any(deltas[:, steps:]) or np.any(deltas[:, :, len(axes):]):
        raise ValueError("Perturbation outside active guidance axes or steps")
    norms = np.linalg.norm(deltas, axis=(1, 2))
    if (norms > radius + 1e-8).any():
        raise ValueError("Perturbation exceeds step_norm")
    if row["schema"] == V1:
        if not np.allclose(deltas[3], -deltas[4], atol=1e-8, rtol=0):
            raise ValueError("Reverse gradient must negate the contrastive perturbation")
        if abs(norms[3] - norms[5]) > 1e-8:
            raise ValueError("Random control must match the contrastive L2 norm")
    elif not np.allclose(norms[1:3], norms[3:5], atol=1e-8, rtol=0):
        raise ValueError("Each random control must match its direct perturbation L2 norm")
    return {name: recorded + delta for name, delta in zip(branches, deltas)}


def _check_index(rows, preferences_dir):
    provenance = {k: rows[0][k] for k in ("preferences_fingerprint", "checkpoint_sha256",
                                         "feature_cache_sha256", "step_norm", "xyz_limit", "split", "seed")}
    if provenance["split"] not in ("validation", "test"):
        raise ValueError("Replay requires a held-out split")
    if provenance["preferences_fingerprint"] != preference_fingerprint(preferences_dir):
        raise ValueError("Replay belongs to different preference indices")
    if len(set(r["pair_id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate pair_id")
    for key in ("checkpoint_sha256", "feature_cache_sha256"):
        if len(bytes.fromhex(provenance[key])) != 32:
            raise ValueError("Invalid " + key)
    index = PairIndex(preferences_dir, provenance["split"])
    swaps = {p["pair_id"]: p for p in index.pair_rows if p["pair_type"] == "instruction_swap"}
    for row in rows:
        pair = swaps.get(row["pair_id"])
        if not pair:
            raise ValueError("Replay row must reference an instruction_swap in this split")
        window = index.windows[pair["positive_window_id"]]
        source = index.source_manifest[window["source_id"]]
        expected = dict(provenance, schema=rows[0]["schema"], source_sha256=source["sha256"])
        for key in ("source_id", "trajectory_id", "window_id", "window_start", "phase", "split_group_id"):
            expected[key] = window[key]
        for direction, match_id in (("target", pair["positive_match_id"]), ("distractor", pair["negative_match_id"])):
            match = index.matches[match_id]
            expected[direction + "_object_id"] = match["scoring_object_id"]
            expected[direction + "_prompt"] = match["scoring_prompt"]
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError("{}: inconsistent {}".format(row["pair_id"], key))
    PreferenceDataset(preferences_dir).validate_sources(check_hash=True)
    return index, provenance


def _recording(group, window, row):
    """Read a verified five-step recording before constructing replay branches."""
    start = window["window_start"]
    end = start + 5
    query = window["policy_query_id"]
    query_start = group["policy_queries/query_{:06d}".format(query)].attrs["observation_index"]
    if (group.file.attrs["schema_version"] != SCHEMA_VERSION or window["window_length"] != 5
            or start != query_start or group.attrs["split_group_id"] != window["split_group_id"]
            or group.attrs["scene_id"] != window["scene_id"]
            or group.attrs["actual_picked_object_id"] != row["target_object_id"]):
        raise ValueError("Window and original episode disagree")
    recorded = load_window(group, query, 5)["actions"]
    names = [v.decode() if isinstance(v, bytes) else str(v) for v in group["object_names"][:]]
    ids = [names.index(row[key]) for key in ("target_object_id", "distractor_object_id")]
    init = group["source_init_state"][:]
    if hashlib.sha256(init.astype("<f8").tobytes()).hexdigest() != group.attrs["init_state_sha256"]:
        raise ValueError("Initial state hash mismatch")
    prefix = group["actions"][:start]
    states = group["states"][:end + 1]
    eef = group["obs/ee_pos"][:end + 1]
    objects = group["label_evidence/object_positions"][start]
    if (len(states) != end + 1 or eef.shape != (end + 1, 3) or objects.shape != (len(names), 3)
            or any(not np.isfinite(x).all() for x in (init, prefix, states, eef, objects))):
        raise ValueError("Incomplete or nonfinite replay evidence")
    return dict(init=init, names=names, objects=objects, goals=objects[ids], states=states, eef=eef,
                prefix=prefix), recorded


def _source(group, window, row):
    data, recorded = _recording(group, window, row)
    data["branches"] = _commands(row, recorded)
    return data


def _make_env(group, config):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    root = Path(get_libero_path("bddl_files")).resolve()
    path = (root / group.attrs["task_key"]).resolve()
    if root not in path.parents:
        raise ValueError("Recorded task lies outside the BDDL root")
    if hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest() != group.attrs["bddl_sha256"]:
        raise ValueError("Installed task BDDL differs from the original collection")
    return OffScreenRenderEnv(bddl_file_name=str(path), camera_heights=config["render_size"],
                              camera_widths=config["render_size"],
                              horizon=config["max_steps"] + config["num_steps_wait"] + 1)


def _run_branch(env, group, config, data, name, atol):
    # Flattened states alone omit controller internals. Reconstruct from reset
    # and compare the entire history and the baseline continuation to the log.
    env.seed(int(group.attrs["env_seed"]))
    env.reset()
    obs = env.set_init_state(data["init"].copy())
    controller = json.loads(_controller_config_json(env.robots[0]))
    if env.env.control_freq != group.attrs["control_freq"] or controller != json.loads(
            group.attrs["controller_config_json"]):
        raise ReplayMismatch("controller_mismatch")
    for _ in range(config["num_steps_wait"]):
        obs, _, done, _ = env.step(DUMMY_ACTION)
        if done:
            raise ReplayMismatch("terminated_during_warmup")

    def check(t):
        for key, value in (("states", env.get_sim_state()), ("eef", obs["robot0_eef_pos"])):
            if np.shape(value) != data[key][t].shape or not np.allclose(value, data[key][t], rtol=0, atol=atol):
                raise ReplayMismatch("history_mismatch" if t <= len(data["prefix"]) else "baseline_mismatch")

    check(0)
    for t, action in enumerate(data["prefix"], start=1):
        obs, _, done, _ = env.step(action.tolist())
        if done:
            raise ReplayMismatch("terminated_during_history")
        check(t)
    body_ids = [env.env.obj_body_id[obj] for obj in data["names"]]
    if not np.allclose(env.sim.data.body_xpos[body_ids], data["objects"], atol=atol, rtol=0):
        raise ReplayMismatch("object_layout_mismatch")
    p0 = np.array(obs["robot0_eef_pos"], copy=True)
    for step, action in enumerate(data["branches"][name], start=1):
        obs, _, done, _ = env.step(action.tolist())
        if done and step < 5:
            raise ReplayMismatch("terminated_during_window")
        if name == "original":
            check(len(data["prefix"]) + step)
    p1 = np.asarray(obs["robot0_eef_pos"])
    if not np.isfinite(p1).all():
        raise ReplayMismatch("nonfinite_endpoint")
    # Hold object centers fixed at query start so moving a grasped object
    # cannot masquerade as reaching toward it.
    goals = data["goals"]
    d0, d1 = goals - p0, goals - p1
    progress = 1000 * (np.linalg.norm(d0, axis=1) - np.linalg.norm(d1, axis=1))
    xy = 1000 * (np.linalg.norm(d0[:, :2], axis=1) - np.linalg.norm(d1[:, :2], axis=1))
    return {"target_mm": float(progress[0]), "distractor_mm": float(progress[1]),
            "relative_xy_mm": float(xy[0] - xy[1]),
            "relative_mm": float(progress[0] - progress[1]), "endpoint_m": p1.tolist()}


def _collection_branch(row, prompt):
    """Exact text matching only. The requested object may be absent from this pair."""
    if row["target_prompt"] == row["distractor_prompt"]:
        raise ValueError("Instruction swap requires distinct prompts")
    if prompt == row["target_prompt"]:
        return "matched"
    if prompt == row["distractor_prompt"]:
        return "alternate"
    return None


def _direct_effect(rows, name):
    summary = {"pairs": len(rows), "windows": len({r["window_id"] for r in rows})}
    if not rows:
        return summary
    # All relative distances in an individual case use matched minus alternate.
    # For the alternate instruction, reverse only the relative metric's sign.
    sign = 1 if name == "matched" else -1
    absolute = "target_mm" if name == "matched" else "distractor_mm"

    def progress(branch, metric):
        direction = 1 if metric == absolute else sign
        return np.array([direction * r["branches"][branch][metric] for r in rows])

    for label, metric in (("absolute", absolute), ("relative", "relative_mm"), ("relative_xy", "relative_xy_mm")):
        guided = progress(name, metric)
        gain = guided - progress("original", metric)
        summary["mean_" + label + "_progress_mm"] = float(guided.mean())
        summary["mean_" + label + "_gain_mm"] = float(gain.mean())
        summary["mean_" + label + "_gain_over_random_mm"] = float((guided - progress(name + "_random", metric)).mean())
        if label == "relative":
            summary["positive_fraction"] = float(np.mean(gain > 0))
    return summary


def _summarize(rows, schema):
    complete = [r for r in rows if r["status"] == "complete"]
    result = {"requested": len(rows), "complete": len(complete),
              "skipped": dict(Counter(r["reason"] for r in rows if r["status"] == "skipped")),
              "initial_states": len({r["split_group_id"] for r in complete})}
    if schema == V2:
        result["windows"] = len({r["window_id"] for r in complete})
        result["by_collection_branch"] = {"neither_pairs": sum(r["collection_branch"] is None for r in complete)}
        for name in ("matched", "alternate"):
            result[name] = _direct_effect(complete, name)
            subset = [r for r in complete if r["collection_branch"] == name]
            result["by_collection_branch"][name] = _direct_effect(subset, name)
        return result
    if not complete:
        return result
    for name, sign in (("target", 1), ("distractor", -1), ("contrastive", 1), ("reverse", -1)):
        def gain(baseline, metric="relative_mm"):
            return np.array([sign * (r["branches"][name][metric] - r["branches"][baseline][metric])
                             for r in complete])
        gains = gain("original")
        summary = {"mean_relative_gain_mm": float(gains.mean()),
                   "mean_relative_xy_gain_mm": float(gain("original", "relative_xy_mm").mean()),
                   "positive_fraction": float(np.mean(gains > 0))}
        if name in ("contrastive", "reverse"):
            summary["mean_relative_gain_over_random_mm"] = float(gain("random").mean())
        result[name] = summary
    return result


def replay(preferences_dir, replay_input, output, *, phase=None, limit=0, atol=1e-5, validate_only=False,
           env_factory=_make_env):
    """Verify complete case groups and write a non-overwriting diagnostic report."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if limit < 0 or not np.isfinite(atol) or atol < 0:
        raise ValueError("Expected nonnegative limit and finite nonnegative atol")
    digest = file_sha256(replay_input)
    rows = list(read_jsonl(replay_input))
    if rows and (rows[0].get("schema") not in SCHEMAS or any(r.get("schema") != rows[0]["schema"] for r in rows)):
        raise ValueError("Mixed or unsupported replay schema")
    # A pilot run (--limit) must not hide a mixed ablation file.
    if rows:
        axes, steps = _guidance_mode(rows[0])
        if any(_guidance_mode(r) != (axes, steps) or r["step_norm"] != rows[0]["step_norm"]
               or r["xyz_limit"] != rows[0]["xyz_limit"] for r in rows):
            raise ValueError("Mixed guidance configuration in replay plan")
    rows = [r for r in rows if phase is None or r["phase"] == phase]
    rows = rows[:limit] if limit else rows
    if not rows:
        raise ValueError("No replay rows selected")
    schema = rows[0]["schema"]
    index, provenance = _check_index(rows, preferences_dir)
    if schema == V2:
        provenance.update(guidance_axes=axes, guidance_steps=steps)
    cases = []
    env, current = None, None
    try:
        for row in rows:
            case = {key: row[key] for key in IDENTITY}
            cases.append(case)
            with h5py.File(index.source_paths[row["source_id"]], "r") as handle:
                group = handle["data/" + row["trajectory_id"]]
                data = _source(group, index.windows[row["window_id"]], row)
                prompt = group.attrs["collection_prompt"]
                if isinstance(prompt, bytes):
                    prompt = prompt.decode("utf-8")
                branch = _collection_branch(row, prompt)
                if row.get("collection_prompt", prompt) != prompt or row.get("collection_branch", branch) != branch:
                    raise ValueError("Collection instruction disagrees with original episode")
                case.update(collection_prompt=prompt, collection_branch=branch,
                            target_prompt=row["target_prompt"], distractor_prompt=row["distractor_prompt"])
                if validate_only:
                    case["status"] = "validated"
                    continue
                config = json.loads(handle.attrs["config_json"])
                key = row["source_id"], group.attrs["task_key"]
                if current != key:
                    if env is not None:
                        env.close()
                        env = None
                    env = env_factory(group, config)
                    current = key
                branches = {}
                try:
                    for name in SCHEMAS[schema]:
                        branches[name] = _run_branch(env, group, config, data, name, atol)
                except ReplayMismatch as error:
                    case.update(status="skipped", reason=str(error), branch=name)
                else:
                    case.update(status="complete", branches=branches)
                print("{}/{} {} {}".format(len(cases), len(rows), row["window_id"], case["status"]), flush=True)
    finally:
        if env is not None:
            env.close()
    if (digest != file_sha256(replay_input)
            or provenance["preferences_fingerprint"] != preference_fingerprint(preferences_dir)):
        raise ValueError("Replay input or preference indices changed during processing")
    report = dict(provenance, schema="pick_guidance_replay_v2" if schema == V2 else "pick_guidance_replay_v1",
                  input_schema=schema, replay_input_sha256=digest, atol=atol,
                  validate_only=validate_only, cases=cases, validated=len(cases),
                  interpretation="Relative XYZ and planar XY progress over five actions, in mm. "
                                 "Per-branch values use target minus distractor. Summary gains are signed "
                                 "toward each prompted object, relative to the original or random branch. "
                                 "Means weight each complete pair equally. A window can recur with different "
                                 "alternative instructions. Collection branches require exact prompt equality. "
                                 "These paired local changes do not measure final pick success.")
    if not validate_only:
        report["overall"] = _summarize(cases, schema)
        report["by_phase"] = {p: _summarize([r for r in cases if r["phase"] == p], schema)
                              for p in sorted({r["phase"] for r in cases})}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preferences-dir", "replay-input", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase", help="Select one phase, for example target_selection")
    parser.add_argument("--limit", type=int, default=0, help="First N selected pairs, 0 uses all")
    parser.add_argument("--atol", type=float, default=1e-5, help="Absolute tolerance for replay fidelity")
    parser.add_argument("--validate-only", action="store_true", help="Check the selected inputs without LIBERO")
    args = parser.parse_args(argv)
    report = replay(**vars(args))
    print("Validated {} rows. Report: {}".format(report["validated"], args.output))
    if not args.validate_only:
        print(json.dumps(report["overall"], indent=2))
        if not report["overall"]["complete"]:
            raise SystemExit("No complete paired replays. Check skipped cases in the report.")


if __name__ == "__main__":
    main()
