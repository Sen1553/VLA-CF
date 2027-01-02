"""Compare strength 5 with saved CF19 baseline and strength 3 development runs.

Run from the repository root with python -m eval.cf19_s5_probe --n 5.
The original development plan, selected parameters and test split stay untouched.
"""
import argparse
from itertools import groupby
import os
from pathlib import Path
import subprocess
import time

from eval import cf19_online as cf
from eval.cf19_metrics import _paired, summarize

RUN = Path("outputs/pick_scorer/cf19_v1_e2_l1")
SOURCE = RUN / "validation_v1/online"
DEST = RUN / "probe_s5_h0_seed7/online"
ORDER = ("baseline", "full_s3_h0", "full_s5_h0", "aligned_s3_h0", "aligned_s5_h0")


def load_references(n, arms):
    """Read only complete, signed development batches from the same initial states."""
    plan = cf.read_json(SOURCE / "plan.json")
    lock = cf.read_json(SOURCE / "selection.json")
    report = cf.read_json(SOURCE / "dev/summary.json")
    if (plan["schema"] != cf.PROCEDURE or plan["seed"] != 7 or plan["batch_size"] != 5
            or [3.0, 0] not in plan["choices"] or cf.selection(plan, report) != lock):
        raise ValueError("Check the original CF19 plan, seed, batch size and selection.")
    base = []
    for job in cf.schedule(plan, "dev", plan["choices"]):
        if job["start"] < n and job["arm"] in arms:
            base.extend(cf.read_batch(SOURCE, "dev", plan, job))
    if len(base) != 5 * n * len(arms) or set(_paired(base)) != set(arms):
        raise ValueError("Missing baseline / s3 records.")
    return plan, lock, base


def load_prior(n):
    plan, lock, base = load_references(n, ("baseline", "full_s3_h0", "aligned_s3_h0"))
    probe = dict(plan, choices=[[5.0, 0]], source_plan=cf.digest(plan),
                 source_report=lock["development"], purpose="dev_probe_s5_v1")
    jobs = [j for j in cf.schedule(probe, "dev", probe["choices"])
            if j["start"] < n and j["arm"] != "baseline"]
    return probe, jobs, base


def run_jobs(args, plan, jobs, base, *, destination=None, tag_suffix="probe5"):
    """Start one policy at a time and commit only matched five-episode batches."""
    import yaml
    from eval.collect_pick_data import _check_linux_host
    if cf.digest(cf._plan(SOURCE)) != plan["source_plan"]:
        raise ValueError("Original plan changed.")
    paths = yaml.safe_load((Path(os.environ["LIBERO_CONFIG_PATH"])/"config.yaml").read_text())
    for key, folder in (("bddl_files", "bddl_files"), ("init_states", "init_files"),
                        ("assets", "assets"), ("conditions", "conditions")):
        if Path(paths[key]).resolve() != (cf.LIB / folder).resolve():
            raise ValueError("Wrong LIBERO " + key)
    if (not (args.pi / "params").is_dir() or not args.policy_python.is_file()
            or cf.preference_fingerprint(plan["preferences_dir"]) != plan["fingerprint"]
            or any(cf.file_sha256(m["path"]) != m["sha"] for m in plan["models"].values())):
        raise ValueError("Check pi05, Python, frozen scorers and preference cache.")
    _check_linux_host()
    dest = DEST if destination is None else destination
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest/"probe.json").exists():
        cf.write_json(dest/"probe.json", plan)
    tag = "cf19_" + cf.digest(plan)[:8] + "_" + tag_suffix + "_"
    done = 0
    for model, block in groupby(jobs, key=lambda j: j["model"]):
        block = list(block)
        name = tag + model
        parent = Path("rollouts") / name
        _check_linux_host()
        with cf.server(args, plan, block[0]) as proc:
            for job in block:
                t, s = job["task"], job["start"]
                print(f"[{done+1}/{len(jobs)}] {model} {t} init={s}..{s+4}", flush=True)
                _check_linux_host()
                if proc.poll() is not None:
                    raise RuntimeError("Policy server exited")
                pattern = f"*/{t}-guided-i{s:03d}-{s+4:03d}-*"
                prior = set(parent.glob(pattern))
                subprocess.run(cf.client_args(plan, job, args.port, name), check=True)
                created = set(parent.glob(pattern)) - prior
                if len(created) != 1:
                    raise ValueError("Expected one fresh run directory.")
                path = created.pop()
                rows = cf.verify_batch(path, plan, job)
                ref = [r for r in base if r["task"] == t and s <= r["init"] < s + 5]
                _paired(ref + rows)
                batch = dict(job=job, plan=cf.digest(plan), directory=str(path), rows=rows)
                receipt = cf._receipt(dest, "dev", job)
                receipt.parent.mkdir(parents=True, exist_ok=True)
                if receipt.exists():
                    raise RuntimeError("Concurrent run or existing batch. Stop and resume serially.")
                cf.write_json(receipt, dict(batch, digest=cf.digest(batch)))
                done += 1
                if done < len(jobs):
                    time.sleep(5)


def following_table(rows, r, order, comparisons):
    print("\nFollowing (%)    " + " ".join(f"{arm:>16}" for arm in order))
    for label, table in list(r["by_task"].items()) + [("task_mean", r["task_macro"]), ("scene_mean", r["overall"])]:
        print(f"{label:16} " + " ".join(f"{table[a]['success']:16.1%}" for a in order))
    by = _paired(rows)
    result = {}
    for a, b in comparisons:
        diffs = [int(by[b][k]["success"]) - int(x["success"]) for k, x in by[a].items() if x["status"] == "valid"]
        result[a + "_to_" + b] = dict(valid=len(diffs), gains=diffs.count(1), losses=diffs.count(-1), net=sum(diffs))
        print(f"{a} -> {b}  Following gains={diffs.count(1)} losses={diffs.count(-1)} net={sum(diffs):+d}")
    return result


def report(rows, n):
    path = DEST/"reports"/f"n{n:02d}"
    r = summarize(rows, path)
    following_table(rows, r, ORDER, (
        ("baseline", "full_s5_h0"), ("baseline", "aligned_s5_h0"),
        ("full_s3_h0", "full_s5_h0"), ("aligned_s3_h0", "aligned_s5_h0"),
        ("full_s5_h0", "aligned_s5_h0")))
    print("Saved:", path/"summary.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, choices=range(5, 51, 5), default=5,
                    help="First N initial states per task, including any completed batches.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Check prior results and print pending work without starting the GPU.")
    ap.add_argument("--pi", type=Path, default=Path.home()/".cache/openpi/openpi-assets/checkpoints/pi05_libero")
    ap.add_argument("--policy-python", type=Path, default=Path("openpi-cf/.venv/bin/python"))
    ap.add_argument("--port", type=int, default=8019)
    args = ap.parse_args(argv)
    if not 0 < args.port < 65536:
        ap.error("Port must be in the range 1..65535")
    plan, jobs, base = load_prior(args.n)
    if (DEST/"probe.json").exists() and cf.read_json(DEST/"probe.json") != plan:
        raise ValueError("Another probe occupies this directory.")
    todo = []
    for j in jobs:
        if cf._receipt(DEST, "dev", j).exists():
            cf.read_batch(DEST, "dev", plan, j)
        else:
            todo.append(j)
    print("Dev 5 tasks, seed 7, s5 h0 | reused baseline/s3:", len(base),
          "| new s5 episodes:", 5 * len(todo), "| new batches:", len(todo), flush=True)
    if args.dry_run:
        return
    if todo:
        run_jobs(args, plan, todo, base)
    rows = list(base)
    for j in jobs:
        rows.extend(cf.read_batch(DEST, "dev", plan, j, verify=True))
    report(rows, args.n)


if __name__ == "__main__":
    main()
