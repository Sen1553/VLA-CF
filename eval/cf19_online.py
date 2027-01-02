"""CF19 paired development and locked testing. Run from the repository root.

The parent uses the LIBERO Python, starts one local policy server at a time,
and launches a fresh simulator client for each small batch. Resume by running
the same command. No training, annotation, or checkpoint writes.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from eval.cf19_metrics import summarize, IDENTITY
from eval.summarize_online_guidance import check_first_close
from eval.task_outcome_metrics import load_task_metadata, PROTOCOL
from pick_scorer.checkpoint import load_checkpoint
from pick_scorer.common import read_json, file_sha256, preference_fingerprint, write_json


SPLIT = Path(__file__).with_name("cf19_split.csv")
LIB = Path("libero/libero")
MODELS = ("full", "aligned")
STAGES = {"dev": "online_dev", "test": "final_test"}
PROCEDURE = "cf19_first_close_xy_v1"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def catalog():
    """Verify the predefined split against this checkout, never from outcomes."""
    conditions = LIB / "conditions"
    tasks, specs, sources, resets = {}, {}, {}, {}
    with SPLIT.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            role, suite, key = (row[k] for k in ("role", "suite", "task_key"))
            if suite not in specs:
                specs[suite] = load_task_metadata(conditions, suite, read_json(conditions / (suite + ".json")))
            spec = specs[suite][key]
            src = spec["original_training"]
            scene = src["suite"] + "/" + src["task"]
            tid = int(row["task_id_0based"])
            task = suite.replace("libero_cf_", "") + f"{tid+1:02d}"
            init = file_sha256((LIB / "init_files" / key).with_suffix(".pruned_init"))
            prompt = key.split("-", 1)[1][:-5].replace("_", " ")
            if (task in tasks or not key.startswith(f"{suite}/{tid+1:02d}-")
                    or spec["following_condition"] != row["following_condition"]
                    or scene != row["source_scene"] or init != row["init_sha256"]
                    or prompt != row["policy_prompt"] or sources.setdefault(scene, role) != role
                    or resets.setdefault(init, role) != role):
                raise ValueError("CF19 split, initial states or task changed: " + key)
            tasks[task] = dict(suite=suite, tid=tid, scene=scene, role=role, prompt=prompt,
                               target=spec["following_condition"].split()[1], spec=spec, task_key=key,
                               init_sha256=init, bddl=file_sha256(LIB / "bddl_files" / key))
    if (Counter(t["role"] for t in tasks.values()) != dict(pick_pool=19, online_dev=5, final_test=16)
            or Counter(sources.values()) != dict(pick_pool=10, online_dev=2, final_test=8)):
        raise ValueError("Expected disjoint CF19 19/5/16 tasks and 10/2/8 source scenes")
    return tasks


def checkpoints(paths):
    records = {k: load_checkpoint(path)[2] for k, path in paths.items()}
    a, b = (records[k] for k in MODELS)
    aligned = dict(b["training_config"])
    extra = aligned.pop("gradient_alignment", {})
    cfg = a["model_config"]
    if (any(a[k] != b[k] for k in ("model_config", "training_cache_sha256", "normalization",
                                   "preferences_fingerprint", "encoder"))
            or a["training_config"] != aligned or "gradient_alignment" in aligned
            or extra.get("weight", 0) <= 0 or extra.get("axes") != "xy"
            or cfg["state_mode"] != "none" or cfg["action_mode"] != "full" or cfg["horizon"] != 5
            or a["encoder"]["config_name"] != "pi05_libero"):
        raise ValueError("Check Full/Aligned order, supervision, no-state setting, indices and encoder")
    return {k: dict(path=str(p.resolve()), sha=file_sha256(p), epoch=records[k]["epoch"])
            for k, p in paths.items()}, a["preferences_fingerprint"]


def plan(args):
    tasks = catalog()
    models, fp = checkpoints(dict(full=args.full, aligned=args.aligned))
    if fp != preference_fingerprint(args.preferences_dir):
        raise ValueError("Not the preference data used by these checkpoints")
    # All 19 training tasks must be from the designated pool.
    with (args.preferences_dir / "windows.jsonl").open(encoding="utf-8") as rows:
        used = {json.loads(line)["task_key"] for line in rows if line.strip()}
    if used != {t["task_key"] for t in tasks.values() if t["role"] == "pick_pool"}:
        raise ValueError("Offline task identities do not match CF19 training split")
    if (any(not math.isfinite(s) or s <= 0 for s in args.strengths)
            or any(h < 0 or h % 5 for h in args.caps) or args.seed < 0 or args.seed >= 2**32
            or args.batch_size < 1 or args.batch_size > 50):
        raise ValueError("Positive strength, nonnegative 5-step caps, uint32 seed and batch-size 1..50 required")
    choices = [[s, h] for s in sorted(set(args.strengths)) for h in sorted(set(args.caps))]
    record = dict(schema=PROCEDURE, tasks=tasks, models=models, choices=choices, seed=args.seed,
                  preferences_dir=str(args.preferences_dir.resolve()), fingerprint=fp, batch_size=args.batch_size)
    root = args.work_dir
    root.mkdir(parents=True, exist_ok=True)
    path = root / "plan.json"
    if path.exists():
        if read_json(path) != record:
            raise ValueError("Plan already exists with different settings. Choose a new work-dir.")
    else:
        if any(root.iterdir()):
            raise ValueError("Use an empty online work-dir")
        write_json(path, record)
    print("Verified CF19. Full / Aligned epochs:", *(m["epoch"] for m in models.values()))
    for stage, role in STAGES.items():
        print(stage, " ".join(k for k, t in tasks.items() if t["role"] == role))
    print("Dev choices [strength, cap]:", choices)
    print("Planned rollouts: dev", 250 * (1 + 2 * len(choices)), "test", 800 * 3)
    print("Saved plan:", path)


def arm_name(model, strength, cap):
    s = str(int(strength)) if float(strength).is_integer() else str(strength)
    return f"{model}_s{s}_h{cap}"


def choose(summary, choices):
    """One common setting for the controlled Full vs Aligned ablation."""
    def rank(setting):
        s, h = setting
        rates = [summary["overall"][arm_name(m, s, h)] for m in MODELS]
        def total(k):
            return round(sum(r[k] for r in rates), 12)
        return -total("pick"), -total("success"), total("no_pick"), s, h or math.inf
    return min(choices, key=rank)


def schedule(plan, stage, choices, pilot=False):
    """Use the same first-close queue flush even for the unassisted control."""
    first = choices[0]
    for model in MODELS:
        for s, h in choices:
            arms = [(arm_name(model, s, h), h)]
            if model == "full" and [s, h] == list(first):
                arms.insert(0, ("baseline", 0))
            for task, spec in plan["tasks"].items():
                if spec["role"] != STAGES[stage] or (pilot and task != "object02"):
                    continue
                for start in range(0, 50, plan["batch_size"]):
                    for arm, cap in arms:
                        if pilot and (start or (s, h) != tuple(first)):
                            continue
                        yield dict(arm=arm, model=model, task=task, strength=s, cap=cap, start=start,
                                   count=min(50 - start, plan["batch_size"]))


def _read_episode(traj, job, spec, directory, *, legacy=False, motion=False):
    from eval.collect_pick_data import guidance_query_key
    log, steps = traj["pick_guidance"], traj["steps"]
    q = log["queries"]
    group = log["split_group_id"]
    arm = "baseline" if job["arm"] == "baseline" else "guided"
    valid = log["status"] == "valid"
    if (log["arm"] != arm or log["guidance_stop"] != "first_close"
            or log["status"] not in ("valid", "invalid_initial") or traj["status"] != log["status"]
            or spec["tid"] != log["task_id"] or not group.startswith(spec["scene"] + "/")
            or log["requested_object"] != spec["target"] or traj["sent_prompt"] != spec["prompt"]
            or traj["following"]["condition"] != spec["spec"]["following_condition"]
            or traj["following"]["success"] != log["following_success"]
            or (valid and (not steps or not q or (not legacy and not log.get("initial_observation_sha256"))))
            or (not valid and (steps or q))):
        raise ValueError("Unexpected prompt, episode or missing observation hash: " + str(directory))
    if valid:
        if legacy and "guided_steps" not in log:
            # December first-close logs predate the counter. Reconstruct it
            # from the recorded close and verify the full query schedule below.
            stop = log["stop_step"]
            guided = stop + 1 if stop is not None else len(steps)
            reason = "first_close" if stop is not None else "episode_end"
            log = dict(log, guided_steps=guided if arm == "guided" else 0,
                       guidance_end_reason=reason if arm == "guided" else "baseline")
        check_first_close(log, steps, job["cap"])
        if any(x["guidance_query_key"] != guidance_query_key(group, 0, x["step"]) for x in q):
            raise ValueError("Unexpected noise key")
        picked = log["picked_object"]
        expected = "correct" if picked == spec["target"] else "wrong" if picked else None
        if (expected and log["first_pick"] != expected) or (
                not expected and log["first_pick"] not in ("no_pick", "ambiguous")):
            raise ValueError("Inconsistent first pick")
    row = dict(arm=job["arm"], task=job["task"], init=log["init_state_id"], scene=spec["scene"],
                group=group, observation=log.get("initial_observation_sha256"), key=q[0]["guidance_query_key"] if q else None,
                prompt=traj["sent_prompt"], target=log["requested_object"], status=log["status"],
                pick=log["first_pick"], success=log["following_success"], touch=traj["following"]["touched"],
                guided_steps=log["guided_steps"], first_xy=[step["action"][:2] for step in steps[:5]],
                picked=log["picked_object"], directory=str(directory))
    if motion:
        stop = log.get("stop_step")
        row.update(close_step=stop + 1 if stop is not None else None,
                   z30_mm=1000 * steps[29]["eef_pos"][2] if len(steps) >= 30 else None)
    return row


def verify_batch(directory, plan, job, *, legacy=False, motion=False):
    cfg = read_json(directory / "run_config.json")
    args = cfg["args"]
    if legacy:
        args = dict(args)
        args.setdefault("guidance_max_steps", 0)
    spec = plan["tasks"][job["task"]]
    mode = "baseline" if job["arm"] == "baseline" else "guided"
    expected = dict(task_suite_name=spec["suite"], starting_task_id=spec["tid"], num_tasks=1,
                    init_state_start=job["start"], num_trials_per_task=job["count"], replan_steps=5,
                    guidance_arm=mode, guidance_stop="first_close", guidance_max_steps=job["cap"],
                    seed=plan["seed"], num_steps_wait=10, resize_size=224, use_custom_conditions=True)
    axes = job.get("axes", "xy")
    settings = dict(guidance="direct_" + axes, guidance_axes=axes, guidance_normalization="unit",
                    guidance_strength=job["strength"], guidance_max_time=.5, guidance_rng="per_query_v1",
                    scorer_state_mode="none", scorer_sha256=(None if job["model"] == "oracle"
                                                             else plan["models"][job["model"]]["sha"]),
                    seed=plan["seed"], sampling_num_steps=10)
    server = cfg["server_metadata"]
    if job["model"] == "oracle":
        from eval.train6_oracle_client import check_metadata
        check_metadata(plan, server)
        expected["oracle_plan"] = plan["manifest"]
        settings["guidance"] = "oracle_xy"
    elif args.get("oracle_plan") is not None:
        raise ValueError("Oracle rollouts cannot enter standard evaluation")
    if (any(args[k] != v for k, v in expected.items())
            or any(server[k] != v for k, v in settings.items())
            or server["training_config"] != "pi05_libero" or cfg["input_modality"] != "vision_language"
            or cfg["evaluation_protocol"] != PROTOCOL):
        raise ValueError("Wrong experiment configuration in " + str(directory))
    rows = [_read_episode(read_json(p), job, spec, directory, legacy=legacy, motion=motion)
            for p in sorted((directory / "trajectories").glob("*.json"))]
    if (sorted(r["init"] for r in rows) != list(range(job["start"], job["start"] + job["count"]))
            or len({r["group"] for r in rows}) != len(rows)):
        raise ValueError("Incomplete or repeated rollout in " + str(directory))
    return sorted(rows, key=lambda r: r["init"])


def server_args(py, pi, plan, job, port):
    if job["model"] == "oracle":
        return [str(py), "-u", "-m", "pick_scorer.serve_oracle", "--checkpoint-dir", str(pi),
                "--jacobian-sha256", plan["jacobian_sha"], "--strength", str(job["strength"]),
                "--seed", str(plan["seed"]), "--host", "127.0.0.1", "--port", str(port)]
    prefs = plan["preferences_dir"]
    return [str(py), "-u", "-m", "pick_scorer.serve_guided", "--checkpoint-dir", str(pi),
            "--checkpoint", plan["models"][job["model"]]["path"],
            *(["--preferences-dir", prefs] if prefs is not None else []),
            "--axes", job.get("axes", "xy"), "--normalization", "unit", "--max-time", "0.5",
            "--strength", str(job["strength"]),
            "--seed", str(plan["seed"]), "--host", "127.0.0.1", "--port", str(port)]


def client_args(plan, job, port, name):
    spec = plan["tasks"][job["task"]]
    identity = (["--args.oracle_plan", plan["manifest"]] if job["model"] == "oracle" else
                ["--args.expected_scorer_sha256", plan["models"][job["model"]]["sha"]])
    return [sys.executable, "-X", "faulthandler", "-u", "-m", "eval.main_cf",
            "--args.host", "127.0.0.1", "--args.port", str(port),
            "--args.task_suite_name", spec["suite"], "--args.starting_task_id", str(spec["tid"]),
            "--args.num_tasks", "1", "--args.init_state_start", str(job["start"]),
            "--args.num_trials_per_task", str(job["count"]), "--args.replan_steps", "5",
            "--args.guidance_arm", "baseline" if job["arm"] == "baseline" else "guided",
            "--args.guidance_stop", "first_close", "--args.guidance_max_steps", str(job["cap"]),
            "--args.expected_guidance_strength", str(job["strength"]),
            *identity,
            "--args.seed", str(plan["seed"]), "--args.expected_modality", "vision_language",
            "--args.low_load", "--args.model_name", name]


@contextmanager
def server(args, plan, job):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(Path("openpi-cf/src").resolve()),
        str(Path("openpi-cf/packages/openpi-client/src").resolve()), env.get("PYTHONPATH", "")])
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))  # Never attach to an unrelated server.
    cmd = server_args(args.policy_python, args.pi, plan, job, args.port)
    print("Starting", job["model"], "strength", job["strength"], "port", args.port, flush=True)
    proc = subprocess.Popen(cmd, env=env)
    try:
        for _ in range(900):
            if proc.poll() is not None:
                raise RuntimeError(f"Policy process exited with status {proc.returncode}")
            conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3)
            try:
                conn.request("GET", "/healthz")
                if conn.getresponse().status == 200:
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(1)
        else:
            raise TimeoutError("Policy did not become ready")
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _receipt(root, stage, job):
    return root / stage / "batches" / job["arm"] / f"{job['task']}_{job['start']:02d}.json"


def read_batch(root, stage, plan, job, verify=False):
    path = _receipt(root, stage, job)
    batch = read_json(path)
    signed = batch.pop("digest")
    if (batch["job"] != job or batch["plan"] != digest(plan) or digest(batch) != signed):
        raise ValueError("Mismatched or damaged batch: " + str(path))
    if verify and verify_batch(Path(batch["directory"]), plan, job,
                               motion=job.get("motion", False)) != batch["rows"]:
        raise ValueError("Batch differs from saved logs: " + str(path))
    return batch["rows"]


def record_batch(root, stage, plan, job, directory):
    rows = verify_batch(directory, plan, job)
    if job["arm"] != "baseline":
        first_s = job["strength"] if stage == "test" else plan["choices"][0][0]
        base = dict(job, arm="baseline", cap=0, model="full", strength=first_s)
        old = read_batch(root, stage, plan, base)
        for x, y in zip(old, rows):
            mismatch = [k for k in IDENTITY if x[k] != y[k]]
            if mismatch:
                raise ValueError(f"Unpaired {job['task']} init={y['init']} fields={mismatch}")
    batch = dict(job=job, plan=digest(plan), directory=str(directory), rows=rows)
    receipt = _receipt(root, stage, job)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt, dict(batch, digest=digest(batch)))


def _plan(root):
    plan = read_json(root / "plan.json")
    if plan["schema"] != PROCEDURE or plan["tasks"] != catalog():
        raise ValueError("Task catalog or evaluation protocol changed")
    return plan


def selection(plan, report):
    s, h = choose(report, plan["choices"])
    return dict(plan=digest(plan), development=digest(report), strength=s, cap=h,
                rule="Common setting. Maximize mean Full/Aligned scene-macro pick, then success, "
                     "then minimize no_pick, strength, and duration cap (0 means unlimited).")


def test_choices(root, plan):
    path = root / "selection.json"
    if not path.is_file():
        raise ValueError("Run select after completing development, before testing")
    locked = read_json(path)
    report = read_json(root / "dev" / "summary.json")
    if selection(plan, report) != locked:
        raise ValueError("Development results or plan differ from locked selection")
    return [[locked["strength"], locked["cap"]]]


def finish(root, stage):
    plan = _plan(root)
    choices = plan["choices"] if stage == "dev" else test_choices(root, plan)
    jobs = list(schedule(plan, stage, choices))
    missing = [j for j in jobs if not _receipt(root, stage, j).is_file()]
    if missing:
        raise ValueError("Incomplete {}: {} batches missing. Resume run. First: {}".format(stage, len(missing), missing[0]))
    rows = [r for j in jobs for r in read_batch(root, stage, plan, j, verify=True)]
    for arm in {r["arm"] for r in rows}:
        seen = {(r["task"], r["group"]) for r in rows if r["arm"] == arm}
        if len(seen) != (250 if stage == "dev" else 800):
            raise ValueError("Repeated or missing initial state in " + arm)
    result = summarize(rows, root / stage)
    if stage == "dev":
        chosen = selection(plan, result)
        target = root / "selection.json"
        if target.exists() and read_json(target) != chosen:
            raise ValueError("Refusing to replace a locked selection")
        write_json(target, chosen)
        print("Locked for Full and Aligned: strength =", chosen["strength"], "cap =", chosen["cap"])
    else:
        for name, comp in result["comparisons"].items():
            print(name, "pick delta {:+.2f} pp, paired scene bootstrap 95% CI {}".format(
                comp["pick_delta_pp"], comp["pick_ci95_pp"]))
    print("Saved results:", root / stage / "summary.json")


def run(args):
    from itertools import groupby
    root, stage = args.work_dir, args.split
    plan = _plan(root)
    choices = plan["choices"] if stage == "dev" else test_choices(root, plan)
    if args.pilot and stage != "dev":
        raise ValueError("Pilot is for development only")
    if not math.isfinite(args.pause) or args.pause < 0 or not 0 < args.port < 65536:
        raise ValueError("Check port and batch pause")
    jobs = list(schedule(plan, stage, choices, args.pilot))
    if args.task:
        jobs = [j for j in jobs if j["task"] == args.task]
        if not jobs:
            raise ValueError("Task not in the requested stage or pilot")
    todo = []
    for j in jobs:
        if _receipt(root, stage, j).exists():
            read_batch(root, stage, plan, j)
        else:
            todo.append(j)
    print(stage, "batches", len(jobs), "pending", len(todo), "new episodes", sum(j["count"] for j in todo))
    if not todo:
        return
    tag = "cf19_" + digest(plan)[:8] + "_" + stage
    if args.dry_run:
        for _, group in groupby(todo, key=lambda j: j["arm"]):
            j = next(group)
            print(" ".join(client_args(plan, j, args.port, tag + "_" + j["model"])))
        return
    if (preference_fingerprint(plan["preferences_dir"]) != plan["fingerprint"]
            or any(file_sha256(m["path"]) != m["sha"] for m in plan["models"].values())):
        raise ValueError("Check preferences and frozen scorer identities")
    execute_batches(args, plan, todo, tag, stage,
                    lambda job, path: record_batch(root, stage, plan, job, path))


def execute_batches(args, plan, todo, tag, stage, commit):
    """Run one local server per model/strength/axes block and one client per batch."""
    from itertools import groupby
    import yaml
    config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    paths = yaml.safe_load(config.read_text(encoding="utf-8"))
    for key, folder in (("bddl_files", "bddl_files"), ("init_states", "init_files"),
                        ("assets", "assets"), ("conditions", "conditions")):
        if Path(paths[key]).resolve() != (LIB / folder).resolve():
            raise ValueError(f"Wrong LIBERO {key} in {config}")
    if not (args.pi / "params").is_dir() or not args.policy_python.is_file():
        raise ValueError("Check policy checkpoint and policy Python location")
    from eval.collect_pick_data import _check_linux_host
    done = 0
    for (model, _, _), group in groupby(todo, key=lambda j: (j["model"], j["strength"], j.get("axes", "xy"))):
        batch = list(group)
        name = tag + "_" + model
        parent = Path("rollouts") / name
        _check_linux_host()
        with server(args, plan, batch[0]) as proc:
            for job in batch:
                task, start = job["task"], job["start"]
                end = start + job["count"] - 1
                arm = "baseline" if job["arm"] == "baseline" else "guided"
                pattern = f"*/{task}-{arm}-i{start:03d}-{end:03d}-*"
                old = set(parent.glob(pattern))
                desc = f"{stage} {job['arm']} {task} init={start}..{end}"
                print(f"[{done + 1}/{len(todo)}] {desc}", flush=True)
                try:
                    if proc.poll() is not None:
                        raise RuntimeError("Policy server exited")
                    subprocess.run(client_args(plan, job, args.port, name), check=True)
                    created = set(parent.glob(pattern)) - old
                    if len(created) != 1:
                        raise ValueError("Expected one new run directory matching " + pattern)
                    commit(job, created.pop())
                except Exception:
                    print("Uncommitted batch:", desc, "Resume using the same command.", flush=True)
                    raise
                done += 1
                if done < len(todo):
                    time.sleep(args.pause)
    print("Completed", done, "new batches. Re-running skips verified batches.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    for command in ("plan", "run", "select", "summary"):
        parser = commands.add_parser(command)
        parser.add_argument("--work-dir", type=Path, required=True)
        if command == "plan":
            for key in ("preferences-dir", "full", "aligned"):
                parser.add_argument("--" + key, type=Path, required=True)
            parser.add_argument("--strengths", nargs="+", type=float, default=[1., 3.])
            parser.add_argument("--caps", nargs="+", type=int, default=[0, 30])
            parser.add_argument("--batch-size", type=int, default=5)
            parser.add_argument("--seed", type=int, default=7)
        elif command == "run":
            parser.add_argument("--split", choices=STAGES, required=True)
            parser.add_argument("--task", help="Run one task, e.g. object02")
            parser.add_argument("--pilot", action="store_true", help="First development batch per model")
            parser.add_argument("--dry-run", action="store_true")
            parser.add_argument("--policy-python", type=Path, default=Path("openpi-cf/.venv/bin/python"))
            parser.add_argument("--pi", type=Path, default=Path.home()/".cache/openpi/openpi-assets/checkpoints/pi05_libero")
            parser.add_argument("--port", type=int, default=8019)
            parser.add_argument("--pause", type=float, default=5., help="Seconds to rest between batches")
    args = ap.parse_args(argv)
    if args.command == "plan":
        plan(args)
    elif args.command == "run":
        run(args)
    else:
        finish(args.work_dir, "dev" if args.command == "select" else "test")


if __name__ == "__main__":
    main()
