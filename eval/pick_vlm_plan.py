"""Offline planning for pairwise VLM judgments. No model or network dependencies."""

import base64
from collections import Counter, defaultdict
import hashlib
from html import escape
import json
import os
from pathlib import Path
import random
import re
import tempfile

if __package__:
    from .pick_preference_dataset import PreferenceDataset
    from .pick_vlm_camera import ProjectionError
    from .pick_vlm_frames import FrameReader
    from .pick_vlm_markers import MarkerError, render_reference
    from .pick_vlm_scene import inventory_text
    from .pick_window_labels import DIRECTIONAL_VERSION
else:
    from pick_preference_dataset import PreferenceDataset
    from pick_vlm_camera import ProjectionError
    from pick_vlm_frames import FrameReader
    from pick_vlm_markers import MarkerError, render_reference
    from pick_vlm_scene import inventory_text
    from pick_window_labels import DIRECTIONAL_VERSION


VERSION = "vlm_instruction_preference_v1"
# Reconsider geometric vetoes. Never reinstate contact, multiple grasps,
# unconfirmed retries, stationary motion, or known shared prefixes.
RECONSIDER = {"ambiguous_motion", "local_target_not_confirmed", "insufficient_target_progress"}


def read_rows(folder, name):
    with (folder / (name + ".jsonl")).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2, allow_nan=False)
        fp.write("\n")


def relative(path, root):
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:  # Windows volumes
        return str(path)


def original(directory):
    ds = PreferenceDataset(directory)
    if ds.manifest["label_version"] != DIRECTIONAL_VERSION or ds.manifest["config"]["window_length"] != 5:
        raise ValueError("Expected directional_approach_v2 preferences with five executed steps")
    episodes = read_rows(directory, "episodes")
    windows = list(ds.iter_review_windows())
    fp = digest([ds.manifest, episodes, windows])
    return ds.manifest, episodes, windows, fp


def _targets(manifest, episodes):
    # Use training pick events *before* the direction filter. Using V2
    # active_objects would exclude an entire class in stacked scenes.
    groups = defaultdict(set)
    for e in episodes:
        if e["eligible"] and e["split"] == "train":
            groups[e["scene_variant_id"], e["actual_picked_object_id"]].add(
                (e["source_id"], e["trajectory_id"]))
    minimum = manifest["config"]["min_train_trajectories"]
    return {scene: sorted(o for o in catalog if len(groups[scene, o]) >= minimum)
            for scene, catalog in manifest["catalogs"].items()}


def _sample(rows, limit, seed):
    """Round-robin over actual outcomes and V2 keep/skip strata for an audit."""
    if not limit or len(rows) <= limit:
        return rows
    pools = defaultdict(list)
    for row in rows:
        pools[row["split"], row["picked"], row["v2_status"]].append(row)
    rng = random.Random(seed)
    groups = sorted(pools)
    rng.shuffle(groups)
    for pool in pools.values():
        rng.shuffle(pool)
        pool.sort(key=lambda r: 11 <= r["steps_to_close"] <= 30)
    selected = []
    while len(selected) < limit:
        for key in groups:
            if pools[key]:
                selected.append(pools[key].pop())
                if len(selected) == limit:
                    break
    return selected


def _task_number(task):
    match = re.search(r"(?:^|/)(\d+)-", task)
    return int(match.group(1)) if match else None


def _candidates(reader, windows, episodes, targets, args):
    groups = defaultdict(list)
    audit = Counter()
    found = set()
    index = {(e["source_id"], e["trajectory_id"]): e for e in episodes}
    for w in windows:
        if w["split"] not in args.splits:
            continue
        e = index[w["source_id"], w["trajectory_id"]]
        target, scene = w["trajectory_picked_object_id"], w["scene_variant_id"]
        if (w["window_length"] != 5 or e["actual_picked_object_id"] != target
                or any(e[k] != w[k] for k in ("split", "scene_variant_id", "split_group_id"))):
            raise ValueError("Window and episode disagree: " + w["window_id"])
        if not e["eligible"] or e["other_grasps"]:
            audit["ineligible_episode"] += 1
            continue
        if w["label_status"] != "auto_labeled" and w.get("abstain_reason") not in RECONSIDER:
            audit[w.get("abstain_reason") or "veto"] += 1
            continue
        if w["window_start"] + 5 >= w["first_pick_observation_index"]:
            audit["pick_event"] += 1
            continue
        info = reader.info(w)
        task = info["task"]
        found.add(_task_number(task))
        if args.tasks and _task_number(task) not in args.tasks:
            audit["not_requested"] += 1
            continue
        if len(targets[scene]) < 2 or target not in targets[scene]:
            audit["insufficient_train_targets"] += 1
            continue
        close = info["first_close"]
        if close is None or w["window_start"] + 5 >= close:
            audit["not_before_first_close"] += 1
            continue
        steps = close - w["window_start"]
        offsets = [v for v in info["offsets"] if w["window_start"] + v < close]
        if not {0, 5}.issubset(offsets) or not set(offsets) <= {-5, 0, 5, 10}:
            raise ValueError("Missing or invalid comparison frames")
        groups[task].append({
            "task": task, "window_id": w["window_id"], "variant": scene, "split": w["split"],
            "picked": target, "v2_status": w["label_status"], "offsets": offsets,
            "steps_to_close": steps, "stage": "approach_{}".format((steps - 1) // 10),
        })
    if args.tasks and set(args.tasks) - found:
        raise ValueError("No eligible windows for task number(s) {}. Use the 1-based BDDL numbers.".format(
            sorted(set(args.tasks) - found)))
    return groups, audit


def _store_image(folder, data):
    sha = hashlib.sha256(data).hexdigest()
    path = folder / (sha + ".jpg")
    if not path.exists():
        path.write_bytes(data)
    return sha


def _store_url(folder, url):
    prefix = "data:image/jpeg;base64,"
    if not url.startswith(prefix):
        raise ValueError("Expected JPEG data URL")
    return _store_image(folder, base64.b64decode(url[len(prefix):], validate=True))


def _store_frames(folder, frames, offsets):
    # Deduplicate shared query boundaries. Filenames are content hashes, with
    # no episode names, labels or state values in outgoing image data.
    return {str(k): [_store_url(folder, url) for url in frames[k]] for k in offsets}


def _load_image(work, sha):
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid image hash")
    content = (work / "frames" / (sha + ".jpg")).read_bytes()
    if hashlib.sha256(content).hexdigest() != sha:
        raise ValueError("Planned image changed. Recreate the plan in a new directory.")
    return "data:image/jpeg;base64," + base64.b64encode(content).decode("ascii")


def load_reference(work, job):
    if "reference" not in job:
        return None
    ref = job["reference"]
    if (ref["marker_ids"] != [job["a"], job["b"]]
            or ref["main_sha256"] != job["frames"]["0"][0]):
        raise ValueError("Reference image does not match the candidate order or starting frame")
    return _load_image(work, ref["sha256"])


def load_frames(work, item):
    frames = {}
    for offset in item["offsets"]:
        pair = [_load_image(work, sha) for sha in item["frames"][str(offset)]]
        if len(pair) != 2:
            raise ValueError("Expected a main and wrist view at every sampled time")
        frames[offset] = tuple(pair)
    return frames


def write_review(work, plan, decisions=None):
    """Local blind review, with optional offline post-judgment evidence."""
    filename = work / ("review.html" if decisions is not None else "preview.html")
    with filename.open("w", encoding="utf-8") as f:
        f.write("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>VLM · 动作偏好复核</title>
<style>body{font:15px/1.6 system-ui,sans-serif;max-width:1030px;margin:auto;padding:2%;background:#f1f5f9;color:#173147}
article{background:white;padding:16px;border:1px solid #d6e1e9;border-radius:14px;margin-bottom:16px}
section{display:flex;gap:8px;overflow:auto}figure{margin:0;min-width:140px;flex:1;text-align:center}
img{width:100%;display:block;border-radius:6px;margin:5px 0}b,summary{color:#047469}summary{cursor:pointer}
aside{background:#e7f5f2;border-radius:6px;padding:5px}p{margin:6px 0}small{overflow-wrap:anywhere}</style>
<h1>同一动作，两条指令</h1><p>只评价绿色的 0 → +5 步。每列上方为主视角，下方为腕部视角。
两侧灰色时刻仅提供上下文。判断 A、B、两者无明显优势或无法判断。</p>""")
        if plan.get("scene_inventory"):
            f.write("""<style>.scene{margin:10px 0 16px;background:#f2f6fa;padding:12px;border-radius:9px}
.scene p{display:flex;flex-wrap:wrap;align-items:center;gap:6px}.scene span{padding:2px 8px;
border:1px solid #d6e1e9;border-radius:6px;background:white}.scene small{color:#4b6279;margin-right:5px}</style>""")
        if plan.get("mark_candidates"):
            f.write("""<style>.ref{display:flex;align-items:center;gap:18px;margin-bottom:12px}
.ref a{width:min(310px,45%);flex:none}.ref img{border-radius:10px}
.ref small{color:#4b6279}.ref p{margin:12px 0}
@media(max-width:620px){.ref{display:block}.ref img{max-width:320px}}</style>
<p>编号图只用于识别物体，取自第 0 步主视角。点击可放大核对指示点。下方是原始双视角画面。</p>""")
        for i, job in enumerate(plan["jobs"], 1):
            f.write("<article><b>#{}</b>".format(i))
            if "inventory" in job:
                f.write('<div class="scene">')
                for k, label in (("objects", "场景物体"), ("fixtures", "固定设施")):
                    if job["inventory"][k]:
                        f.write("<p><small>{}</small>".format(label))
                        for name, count in job["inventory"][k].items():
                            f.write("<span>{} × {}</span>".format(escape(name), count))
                        f.write("</p>")
                f.write("</div>")
            if "reference" in job:
                path = "frames/{}.jpg".format(job["reference"]["sha256"])
                f.write('<div class="ref"><a href="{0}" target="_blank" rel="noopener">'
                        '<img loading="lazy" src="{0}" alt="起始帧候选物体编号"></a>'
                        '<div><small>候选物体 · 第 0 步主视角</small>'
                        '<p><b>1 → A</b>　{1}</p><p><b>2 → B</b>　{2}</p>'
                        '<small>若遮挡或标记错位导致无法确认物体，请选 unknown。</small></div></div>'.format(
                            path, escape(job["prompt_a"]), escape(job["prompt_b"])))
            else:
                f.write("<p>A　{}</p><p>B　{}</p>".format(escape(job["prompt_a"]), escape(job["prompt_b"])))
            f.write("<section>")
            for offset in job["offsets"]:
                f.write("<figure>")
                if offset in (0, 5):
                    f.write("<aside>{}</aside>".format("0 · 起点" if offset == 0 else "+5 · 终点"))
                else:
                    f.write("<div>{:+d} · 上下文</div>".format(offset))
                for sha in job["frames"][str(offset)]:
                    f.write('<img loading="lazy" src="frames/{}.jpg">'.format(sha))
                f.write("</figure>")
            f.write("</section>")
            if decisions is not None:
                d = decisions[i - 1]
                f.write("<details><summary>查看 VLM 选择、校验结果和来源</summary>")
                labels = {"motion": "多帧", "start": "仅起始帧", "reverse": "交换顺序（A、B 与上图相反）"}
                for key, vote in d["votes"].items():
                    f.write("<p>{} · {}　{}</p>".format(labels[key], escape(vote["choice"]), escape(vote["reason"])))
                f.write("<small>{}</small></details>".format(escape(" · ".join([
                    d["result"], "pick=" + job["picked"], job["v2_status"], job["split"],
                    job["window_id"], job["task"]]))))
            f.write("</article>\n")
        f.write("</html>")
    return filename


def plan_requests(args):
    folder, work = args.preferences_dir.resolve(), args.work_dir.resolve()
    if work.exists():
        raise FileExistsError("Use a new work directory or resume with label: {}".format(work))
    if args.limit_per_task < 0 or args.seed < 0:
        raise ValueError("Expected nonnegative limit and seed")
    # A bad or missing camera must not leave a half-written plan behind.
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        stage = Path(tmp) / "plan"
        plan = _prepare_plan(args, folder, stage, work)
        stage.rename(work)
    if plan.get("skipped_references"):
        print("Skipped candidate comparisons:", dict(Counter(
            r["reason"] for r in plan["skipped_references"])))
    print("Planned {} comparisons, {} requests including controls. No network calls.".format(
        len(plan["jobs"]), len(plan["jobs"]) * len(plan["modes"])))
    print("Review:", work / "preview.html")
    return plan


def _prepare_plan(args, folder, work, final_dir):
    manifest, episodes, windows, fp = original(folder)
    targets = _targets(manifest, episodes)
    lookup = {w["window_id"]: w for w in windows}
    jobs = []
    skipped = []
    with FrameReader(folder, args.review_html) as reader:
        groups, audit = _candidates(reader, windows, episodes, targets, args)
        if not groups:
            raise ValueError("No comparable windows. Check training coverage and filters: {}".format(dict(audit)))
        work.mkdir(parents=True)
        (work / "frames").mkdir()
        for task in sorted(groups):
            rows = _sample(groups[task], args.limit_per_task, args.seed)
            print("{}: selected {} of {} windows".format(task, len(rows), len(groups[task])), flush=True)
            for r in sorted(rows, key=lambda x: x["window_id"]):
                w = lookup[r["window_id"]]
                inventory = reader.inventory(w)
                inventory_text(inventory)  # Validate before saving a plan for paid requests.
                raw = reader.frames(w)
                frames = _store_frames(work / "frames", raw, r["offsets"])
                catalog = manifest["catalogs"][r["variant"]]
                for other in targets[r["variant"]]:
                    if other == r["picked"]:
                        continue
                    a, b = sorted((r["picked"], other))
                    key = digest([args.seed, r["window_id"], a, b])
                    if int(key[0], 16) % 2:
                        a, b = b, a
                    if not catalog[a].strip() or not catalog[b].strip() or catalog[a] == catalog[b]:
                        raise ValueError("Cannot distinguish two instructions in catalog")
                    job = dict(r, id=key, a=a, b=b, prompt_a=catalog[a], prompt_b=catalog[b], frames=frames,
                               inventory=inventory)
                    if args.mark_candidates:
                        try:
                            points = reader.projected_points(w, [a, b])
                            ref = render_reference(raw[0][0], *points)
                        except (ProjectionError, MarkerError) as exc:
                            # Never silently fall back to an unmarked vote.
                            skipped.append({"window_id": r["window_id"], "a": a, "b": b, "reason": exc.code})
                            continue
                        job["reference"] = {
                            "sha256": _store_url(work / "frames", ref), "main_sha256": frames["0"][0],
                            "marker_ids": [a, b], "pixel_xy": [[float(x), float(y)] for x, y in points],
                        }
                    jobs.append(job)
    if not jobs:
        raise ValueError("No usable comparisons. Check camera projection and marker spacing: {}".format(
            dict(Counter(r["reason"] for r in skipped))))
    modes = ["motion"] + (["reverse"] if args.reverse_check else []) + (["start"] if args.start_control else [])
    plan = {"version": VERSION, "source": relative(folder, final_dir), "source_fingerprint": fp, "seed": args.seed,
            "media": "review_html" if args.review_html else "hdf5", "train_targets": targets,
            "splits": args.splits, "limit_per_task": args.limit_per_task, "excluded": dict(audit),
            "scene_inventory": True, "modes": modes, "jobs": jobs}
    if args.mark_candidates:
        plan.update(mark_candidates=True, skipped_references=skipped)
    write_review(work, plan)
    write_json(work / "plan.json", plan)
    return plan
