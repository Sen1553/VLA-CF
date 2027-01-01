"""Object02 development ablation: XY/XYZ at S5 with frozen scorers.

Use the original CF19 baseline and S5 XY receipts. Import historical V3 XYZ
separately, or repeat it for a strict initial-image comparison. Only new
rollouts are written. With --aligned, reuse Aligned XY and run only Aligned
XYZ with the same XY-trained weights. Run from the VLA-CF repository root.
"""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
from statistics import median

from eval import cf19_online as cf
from eval.cf19_metrics import IDENTITY, _write_csv
from eval.cf19_s5_probe import RUN, SOURCE, DEST as PROBE


TASK = "object02"
OLD = RUN.parent / "hybrid_v3_full/full/best.npz"
NEW = RUN / "full_seed7/best.npz"
ALIGNED = RUN / "aligned_xy_full_approach_w010_seed7/best.npz"
DEST = RUN / "object02_full_axes_s5_seed7"
ALIGNED_DEST = RUN / "object02_aligned_axes_s5_seed7"
HISTORY = Path("rollouts/pi05/xyz_unit_s5_t0.5_n10_k5_seed7_close/"
               "object02-guided-i000-049-20261221211635045484")
OLD_SHA = "7af03251d12c017dbfb55ab0f445d4ed690d9d44c496d2d430334329cfdd3047"
ORDER = ("baseline", "v3_xy", "v3_xyz", "cf19_xy", "cf19_xyz")


def source_plans():
    dev = cf.read_json(SOURCE / "plan.json")
    probe = cf.read_json(PROBE / "probe.json")
    spec = dev["tasks"][TASK]
    local = cf.catalog()[TASK]
    # Ubuntu recorded LF bytes. Accept a CRLF checkout of the same BDDL.
    normalized = (cf.LIB / "bddl_files" / local["task_key"]).read_text(encoding="utf-8")
    if (dev["schema"] != cf.PROCEDURE or dev["seed"] != 7 or dev["batch_size"] != 5
            or probe != dict(dev, choices=[[5., 0]], source_plan=cf.digest(dev),
                             source_report=cf.read_json(SOURCE / "selection.json")["development"],
                             purpose="dev_probe_s5_v1")
            or spec["role"] != "online_dev" or spec["target"] != "butter_1"
            or spec != dict(local, bddl=hashlib.sha256(normalized.encode()).hexdigest())):
        raise ValueError("Check original CF19 development plan, S5 probe and Object02 catalog")
    return dev, probe


def make_aligned_plan():
    dev, probe = source_plans()
    original = dev["models"]["aligned"]
    sha = cf.file_sha256(ALIGNED)
    if sha != original["sha"]:
        raise ValueError("Aligned checkpoint differs from the S5 XY control")
    meta = cf.load_checkpoint(ALIGNED)[2]
    cfg = meta["model_config"]
    alignment = meta["training_config"].get("gradient_alignment", {})
    if (alignment.get("axes") != "xy" or alignment.get("weight", 0) <= 0
            or cfg["state_mode"] != "none" or cfg["action_mode"] != "full" or cfg["horizon"] != 5
            or meta["encoder"]["config_name"] != "pi05_libero"
            or meta["epoch"] != original["epoch"] or meta["preferences_fingerprint"] != dev["fingerprint"]):
        raise ValueError("Expected the original CF19 XY Aligned scorer with no state input")
    plan = dict(schema="object02_aligned_axes_v1", tasks={TASK: dev["tasks"][TASK]},
                models={"aligned": dict(original, path=ALIGNED.as_posix())},
                preferences_dir=None, seed=7, probe_digest=cf.digest(probe),
                training_axes=alignment["axes"], control_axes="xy", guidance_axes="xyz")
    return plan, dev, probe


def make_plan(old, new):
    dev, probe = source_plans()
    spec = dev["tasks"][TASK]
    models = {}
    for name, path, sha in (("v3", old, OLD_SHA), ("cf19", new, dev["models"]["full"]["sha"])):
        if cf.file_sha256(path) != sha:
            raise ValueError("Wrong Full checkpoint: " + str(path))
        meta = cf.load_checkpoint(path)[2]
        cfg = meta["model_config"]
        if ("gradient_alignment" in meta["training_config"] or cfg["state_mode"] != "none"
                or cfg["action_mode"] != "full" or cfg["horizon"] != 5
                or meta["encoder"]["config_name"] != "pi05_libero"):
            raise ValueError("Expected a preference-only, state-free Full scorer")
        if name == "v3":
            previous = meta
        elif (meta["encoder"] != previous["encoder"] or cfg != previous["model_config"]
              or meta["preferences_fingerprint"] != dev["fingerprint"]):
            raise ValueError("Different policy encoder, head or CF19 preferences")
        models[name] = dict(path=path.as_posix(), sha=sha, epoch=meta["epoch"])
    # Each model has its own normalization and indices inside its checkpoint.
    plan = dict(schema="object02_full_axes_v1", tasks={TASK: spec}, models=models,
                preferences_dir=None, seed=7, probe_digest=cf.digest(probe))
    return plan, dev, probe


def job(arm, start, count=5):
    model, axes = arm.split("_")
    return dict(task=TASK, arm=arm, model=model, axes=axes, strength=5., cap=0,
                start=start, count=count, motion=True)


def check_rows(rows, baseline, *, legacy=False):
    """Never fill in a missing historical image hash with a baseline value."""
    if [r["init"] for r in rows] != [r["init"] for r in baseline]:
        raise ValueError("Unpaired initial state indices")
    for row, base in zip(rows, baseline):
        for field in IDENTITY:
            if legacy and field == "observation" and not row[field]:
                continue
            if row[field] != base[field]:
                raise ValueError(f"Unpaired {field} at init {row['init']}")
        if (row["task"] != TASK or row["status"] != "valid" or not base["observation"]
                or type(row["success"]) is not bool or type(row["touch"]) is not bool):
            raise ValueError("Expected valid, fully evaluated Object02 trials")


def references(dev, probe, n, aligned=False):
    result = {}
    xy = ("aligned_xy", "aligned_s5_h0") if aligned else ("cf19_xy", "full_s5_h0")
    for arm, source, original, label in (("baseline", SOURCE, dev, "baseline"),
                                         (xy[0], PROBE, probe, xy[1])):
        rows = []
        for j in cf.schedule(original, "dev", original["choices"]):
            if j["task"] != TASK or j["arm"] != label or j["start"] >= n:
                continue
            path = cf._receipt(source, "dev", j)
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run in the original Ubuntu experiment directory "
                                        "with the CF19 baseline and s5_probe --n 50 batches.")
            batch = cf.read_batch(source, "dev", original, j)
            directory = Path(batch[0]["directory"])
            if (directory / "run_config.json").is_file():
                measured = cf.verify_batch(directory, original, j, motion=True)
                if [{k: v for k, v in r.items() if k not in ("z30_mm", "close_step")}
                        for r in measured] != batch:
                    raise ValueError("Original rollout and receipt differ: " + str(directory))
                batch = measured
            rows.extend(dict(r, arm=arm) for r in batch)
        if ([r["init"] for r in rows] != list(range(n)) or len({r["group"] for r in rows}) != n
                or any(r["prompt"] != dev["tasks"][TASK]["prompt"]
                       or r["target"] != dev["tasks"][TASK]["target"] for r in rows)):
            raise ValueError("Incomplete development reference: " + label)
        result[arm] = rows
        check_rows(rows, result["baseline"])
    return result


def history(directory, plan, baseline):
    n = len(baseline)
    j = job("v3_xyz", 0, 50)
    rows = cf.verify_batch(directory, plan, j, legacy=True, motion=True)[:n]
    check_rows(rows, baseline, legacy=True)
    # An independent check for policy or noise drift when the old control is available.
    paired = directory / "paired_guidance.json"
    if paired.is_file():
        paths = cf.read_json(paired)["directories"]
        if Path(paths["guided"]).name != directory.name:
            raise ValueError("Historical paired report points to different guided logs")
        control = directory.parent / Path(paths["baseline"]).name
        if (control / "run_config.json").is_file():
            prior = cf.verify_batch(control, plan, dict(j, arm="baseline"), legacy=True)[:n]
            check_rows(prior, baseline, legacy=True)
            diff = max(abs(x - y) for r, b in zip(prior, baseline)
                       for a, c in zip(r["first_xy"], b["first_xy"]) for x, y in zip(a, c))
            if diff > 1e-5:
                raise ValueError(f"Historical baseline first five XY commands differ by up to {diff:g}")
            print(f"Historical baseline first five XY commands checked, max difference {diff:g}")
    print("Archive without image hash:", sum(not r["observation"] for r in rows), "/", n)
    return rows


def commit(root, plan, j, directory, baseline):
    rows = cf.verify_batch(directory, plan, j, motion=True)
    check_rows(rows, baseline[j["start"]:j["start"] + j["count"]])
    batch = dict(job=j, plan=cf.digest(plan), directory=str(directory), rows=rows)
    path = cf._receipt(root, "dev", j)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Already recorded, run one process at a time: " + str(path))
    cf.write_json(path, dict(batch, digest=cf.digest(batch)))


def metrics(rows):
    n = len(rows)
    return dict(n=n, pick=sum(r["pick"] == "correct" for r in rows) / n,
                following=sum(r["success"] for r in rows) / n,
                no_pick=sum(r["pick"] == "no_pick" for r in rows) / n,
                ambiguous=sum(r["pick"] == "ambiguous" for r in rows) / n,
                touch=sum(r["touch"] for r in rows) / n,
                picked=dict(Counter(r["picked"] or r["pick"] for r in rows)))


def contrast(a, b):
    out = {}
    for metric in ("pick", "following", "no_pick"):
        def value(r):
            return r["success"] if metric == "following" else r["pick"] == (
                "correct" if metric == "pick" else "no_pick")
        diffs = [int(value(y)) - int(value(x)) for x, y in zip(a, b)]
        out[metric] = dict(delta_pp=100 * sum(diffs) / len(diffs),
                           gains=[i for i, v in enumerate(diffs) if v > 0],
                           losses=[i for i, v in enumerate(diffs) if v < 0])
    for field in ("close_step", "z30_mm"):
        delta = [y[field] - x[field] for x, y in zip(a, b)
                 if x.get(field) is not None and y.get(field) is not None]
        out[field] = dict(n=len(delta), median_delta=median(delta) if delta else None)
    return out


def report(root, plan, groups, origin):
    n = len(groups["baseline"])
    aligned = "aligned" in plan["models"]
    order = ("baseline", "aligned_xy", "aligned_xyz") if aligned else ORDER
    if aligned and set(groups) != set(order):
        raise ValueError("Expected matching baseline, Aligned XY and Aligned XYZ")
    strict = all(r["observation"] for rows in groups.values() for r in rows)
    out = root / "reports" / f"n{n:02d}"
    if not aligned:
        out = out / origin
    out.mkdir(parents=True, exist_ok=True)
    stats, effects = {}, {}
    title = "Aligned" if aligned else "Full"
    print(f"Object02 {title:<7} N    Pick   Following   NoPick    Touch")
    for arm in order:
        if arm not in groups:
            print(f"{arm:<14}  missing (use --rerun-old-xyz)")
            continue
        check_rows(groups[arm], groups["baseline"], legacy=arm == "v3_xyz" and origin == "archive")
        m = stats[arm] = metrics(groups[arm])
        print(f"{arm:<14} {n:3} {m['pick']:7.1%} {m['following']:10.1%} {m['no_pick']:8.1%} {m['touch']:8.1%}")
    if aligned:
        for arm in order:
            print(arm, "first picks:", stats[arm]["picked"])
    if not strict:
        print("WARNING: historical XYZ lacks initial image hashes. Matched by reset, prompt and noise key only.")
    comparisons = (("aligned_xy", "aligned_xyz"), ("baseline", "aligned_xyz")) if aligned else (
        ("cf19_xy", "cf19_xyz"), ("v3_xy", "v3_xyz"), ("v3_xy", "cf19_xy"), ("v3_xyz", "cf19_xyz"))
    for a, b in comparisons:
        if b not in groups or a not in groups:
            continue
        e = effects[a + "_to_" + b] = contrast(groups[a], groups[b])
        print(f"{a} -> {b}: " + "  ".join(
            f"{k} {e[k]['delta_pp']:+.1f} pp (+{len(e[k]['gains'])}/-{len(e[k]['losses'])})"
            for k in ("pick", "following")))
        if a.endswith("_xy") and b.endswith("_xyz"):
            for k in ("close_step", "z30_mm"):
                if e[k]["n"]:
                    print(f"  {k} median delta {e[k]['median_delta']:+.2f} (n={e[k]['n']})")
    interaction = {}
    if len(stats) == 5:
        for metric in ("pick", "following"):
            delta = (effects["cf19_xy_to_cf19_xyz"][metric]["delta_pp"]
                     - effects["v3_xy_to_v3_xyz"][metric]["delta_pp"])
            interaction[metric] = delta
            print(f"XYZ minus XY, CF19 minus V3 | {metric} {delta:+.1f} pp")
    payload = dict(plan=plan, all_available_images_verified=strict, rates=stats, comparisons=effects)
    if aligned:
        if not effects["aligned_xy_to_aligned_xyz"]["z30_mm"]["n"]:
            print("XY height comparison unavailable. Keep the original S5 rollouts to compare motion.")
    else:
        payload.update(old_xyz_source=origin, axes_effect_cf19_minus_v3_pp=interaction,
                       complete_2x2=len(stats) == 5)
    cf.write_json(out / "summary.json", payload)
    fields = ("picked", "pick", "success", "touch", "close_step", "z30_mm", "observation", "directory")
    _write_csv(out / "paired.csv", [
        dict(init=i, group=r["group"], key=r["key"], **{
            arm + "_" + field: groups[arm][i].get(field)
            for arm in stats for field in fields})
        for i, r in enumerate(groups["baseline"])])
    print("Saved:", out / "summary.json", "and paired.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--n", type=int, choices=range(5, 51, 5), default=50)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--aligned", action="store_true",
                      help="Run only CF19 Aligned XYZ, reusing the XY-trained S5 checkpoint and XY results")
    mode.add_argument("--legacy-dir", type=Path, help="Old XYZ guided i000-049 directory")
    mode.add_argument("--rerun-old-xyz", action="store_true", help="Add a fresh V3 XYZ arm with image hashes")
    parser.add_argument("--policy-python", type=Path, default=Path("openpi-cf/.venv/bin/python"))
    parser.add_argument("--pi", type=Path, default=Path.home()/".cache/openpi/openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--port", type=int, default=8019)
    parser.add_argument("--pause", type=float, default=5.)
    args = parser.parse_args(argv)
    if not 0 < args.port < 65536 or not math.isfinite(args.pause) or args.pause < 0:
        parser.error("Invalid port or batch pause")
    if args.aligned and (args.old or args.new):
        parser.error("--old and --new select Full checkpoints only")
    root = args.work_dir or (ALIGNED_DEST if args.aligned else DEST)
    n = args.n
    plan, dev, probe = make_aligned_plan() if args.aligned else make_plan(args.old or OLD, args.new or NEW)
    manifest = root / "plan.json"
    if manifest.exists():
        if cf.read_json(manifest) != plan:
            raise ValueError("Different plan in " + str(root))
    elif root.exists() and any(root.iterdir()):
        raise ValueError("Expected a fresh output directory or an existing axes plan")
    groups = references(dev, probe, n, args.aligned)
    base = groups["baseline"]
    arms = ["cf19_xyz", "v3_xy"]
    legacy = args.legacy_dir or HISTORY
    origin = "missing"
    if args.aligned:
        arms = ["aligned_xyz"]
    elif args.rerun_old_xyz:
        arms.append("v3_xyz")
        origin = "repeated"
    elif args.legacy_dir or (legacy / "run_config.json").is_file():
        try:
            groups["v3_xyz"] = history(legacy, plan, base)
        except (ValueError, OSError, KeyError) as exc:
            raise ValueError(f"Cannot pair archive ({exc}). Use --rerun-old-xyz.") from exc
        origin = "archive"
    else:
        print("WARNING: no historical XYZ logs. Add --rerun-old-xyz for the fourth arm.")
    todo = []
    for arm in arms:
        for start in range(0, n, 5):
            j = job(arm, start)
            if cf._receipt(root, "dev", j).exists():
                rows = cf.read_batch(root, "dev", plan, j, verify=True)
                check_rows(rows, base[start:start+5])
            else:
                todo.append(j)
    if args.aligned:
        print("CF19 Aligned epoch", plan["models"]["aligned"]["epoch"],
              "| trained XY only, guiding XYZ | S5 unit first_close | paired controls:", n,
              "| remaining:", len(todo), "batches,", 5 * len(todo), "episodes", flush=True)
    else:
        print("V3 epoch", plan["models"]["v3"]["epoch"], "| CF19 epoch", plan["models"]["cf19"]["epoch"],
              "| XYZ reference:", origin, "| remaining:", len(todo), "batches,", 5 * len(todo), "episodes")
    if args.dry_run:
        return
    if todo:
        if args.summary_only:
            parser.error("Incomplete runs. Resume without --summary-only.")
        root.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            cf.write_json(manifest, plan)
        cf.execute_batches(args, plan, todo, "o02_axes_" + cf.digest(plan)[:8], "object02",
                           lambda j, path: commit(root, plan, j, path, base))
    for arm in arms:
        groups[arm] = [r for start in range(0, n, 5)
                       for r in cf.read_batch(root, "dev", plan, job(arm, start), verify=True)]
    report(root, plan, groups, origin)


if __name__ == "__main__":
    main()
