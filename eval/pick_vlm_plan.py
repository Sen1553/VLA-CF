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
    from .pick_hybrid import HYBRID_PLAN_VERSION, V2_HYBRID_VERSION, budget, hybrid_config, route_of, route_plan
    from .pick_preference_dataset import PreferenceDataset
    from .pick_preference_pairs import comparison_catalogs
    from .pick_vlm_camera import ProjectionError
    from .pick_vlm_frames import FrameReader, window_exclusion
    from .pick_vlm_markers import MarkerError, render_reference
    from .pick_vlm_scene import inventory_text
    from .pick_window_labels import DIRECTIONAL_VERSION
else:
    from pick_hybrid import HYBRID_PLAN_VERSION, V2_HYBRID_VERSION, budget, hybrid_config, route_of, route_plan
    from pick_preference_dataset import PreferenceDataset
    from pick_preference_pairs import comparison_catalogs
    from pick_vlm_camera import ProjectionError
    from pick_vlm_frames import FrameReader, window_exclusion
    from pick_vlm_markers import MarkerError, render_reference
    from pick_vlm_scene import inventory_text
    from pick_window_labels import DIRECTIONAL_VERSION


VERSION = "vlm_instruction_preference_v1"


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


def _targets(manifest):
    """An instruction can be compared even if no rollout ever picked its target."""
    return {scene: sorted(catalog) for scene, catalog in comparison_catalogs(manifest).items()}


def _sample(rows, limit, seed, *, prefer_approach=True):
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
        if prefer_approach:
            pool.sort(key=lambda r: 11 <= r["steps_to_close"] <= 30)
    selected = []
    while len(selected) < limit:
        for key in groups:
            if pools[key]:
                selected.append(pools[key].pop())
                if len(selected) == limit:
                    break
    return selected


def _pilot(rows, limit, seed, reader, lookup, targets, config):
    """Stratify the pilot from the full routing, without decoding every video.

    A random handful of windows usually comes from different trajectories.
    Applying the two reviews per trajectory after sampling would therefore
    overestimate costs and promote near-duplicates excluded in the full run.
    """
    candidates = []
    for r in rows:
        r["start_context"] = reader.start_context(lookup[r["window_id"]])
        candidates.extend(dict(r, a=r["picked"], b=other)
                          for other in targets[r["variant"]] if other != r["picked"])
    phases = {j["window_id"]: g["phase"] for j, g in zip(candidates, route_plan(candidates, config))
              if g["route"] == "vlm"}
    # Keep the original pilot's split allocation. Stratify separately inside
    # each split, with no validation/test geometry affecting training choices.
    sizes = Counter(r["split"] for r in _sample(rows, limit, seed))
    selected = []
    for split, size in sizes.items():
        pools = defaultdict(list)
        for r in rows:
            if r["split"] == split:
                phase = phases.get(r["window_id"], "local")
                r["pilot_review_window"] = phase != "local"
                pools[phase].append(r)
        # Largest remainders allocate the exact sample size across phases.
        total = sum(map(len, pools.values()))
        shares = {p: size * len(pool) for p, pool in pools.items()}
        counts = {p: n // total for p, n in shares.items()}
        order = sorted(pools, key=lambda p: (-(shares[p] % total), p))
        for p in order[:size - sum(counts.values())]:
            counts[p] += 1
        for p, n in counts.items():
            if n:
                selected.extend(_sample(pools[p], n, seed, prefer_approach=False))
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
        info = reader.info(w)
        task = info["task"]
        found.add(_task_number(task))
        if args.tasks and _task_number(task) not in args.tasks:
            audit["not_requested"] += 1
            continue
        close = info["first_close"]
        reason = window_exclusion(w, close)
        if reason:
            audit[reason] += 1
            continue
        if target not in targets[scene]:
            audit["picked_object_without_unique_instruction"] += 1
            continue
        if len(targets[scene]) < 2:
            audit["insufficient_catalog_targets"] += 1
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


def write_review(work, plan, decisions=None, *, replay=False):
    """Local blind review, with optional offline post-judgment evidence."""
    filename = work / ("review_v2.html" if replay else "review.html" if decisions is not None else "preview.html")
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
        if "hybrid" in plan:
            counts = budget(plan)
            f.write("<p>共 {comparisons} 个比较，规则通过 {rule} 个，交给 VLM {vlm} 个，"
                    "跳过 {skip} 个。计划请求 {requests} 次，含已启用的对照。</p>".format(**counts))
            if "vlm_reasons" in counts:
                phases = counts["by_phase"]
                f.write("<p>每条轨迹最多复核 {} 个早期比较，中段和近物段合计最多 1 个。"
                        "本次送审覆盖 {} 个不同窗口。</p>".format(
                            plan["hybrid"].get("early_limit", 1), counts["vlm_windows"]))
                f.write("<p>VLM 复核　早期 {} 个 · 中段 {} 个 · 近物段 {} 个</p>".format(
                    *(phases.get(k + "_vlm", 0) for k in ("early", "middle", "near"))))
                if counts["vlm"]:
                    f.write('<style>#only-vlm:checked ~ article.local{display:none}</style>'
                            '<input type="checkbox" id="only-vlm"><label for="only-vlm">只看交给 VLM 的比较</label>')
            if replay:
                f.write("<p>离线回放旧计划，所有采用的投票均来自原缓存，没有新增请求。</p>")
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
            f.write('<article{}><b>#{}</b>'.format(' class="local"' if route_of(job) != "vlm" else "", i))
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
            if "geometry" in job:
                g = job["geometry"]
                phase = {"initial": "起步段", "early": "早期接近", "middle": "中段接近", "near": "近物段",
                         "undefined": "阶段未知"}[g["phase"]]
                route = {"rule": "规则通过", "vlm": "交给 VLM", "skip": "跳过"}[route_of(job)]
                f.write("<details><summary>查看阶段和几何证据</summary><p>{} · {} · {}</p>".format(
                    phase, route, escape(g["reason"])))
                if "distance_ratio" in g:
                    f.write("<p>当前距离为初始距离的 {:.2%}</p>".format(g["distance_ratio"]))
                if "skip_reason" in g:
                    f.write("<p>跳过原因　{}</p>".format(escape(g["skip_reason"])))
                if "review_reason" in g:
                    f.write("<p>复核候选原因　{}</p>".format(escape(g["review_reason"])))
                if "xy_preference" in g:
                    labels = {"picked": "最终抓取物", "rival": "另一候选", "uncertain": "不明确"}
                    f.write("<p>水平判断　{} · 三维判断　{} · 起始距离差（另一候选减最终抓取物）{:+.1f} mm</p>".format(
                        labels[g["xy_preference"]], labels[g["xyz_preference"]], g["start_gap_mm"]))
                    if "xy_gain_lead_mm" in g:
                        f.write("<p>水平接近量优势 {:.2f} mm</p>".format(g["xy_gain_lead_mm"]))
                if "target_gain_mm" in g:
                    f.write("<p>稳定抓取物体相对另一候选的证据（毫米）</p>"
                            "<p>目标接近量 {target_gain_mm:.2f} · 余弦投影优势 {cosine_lead_mm:.2f}"
                            " · 接近量优势 {gain_lead_mm:.2f}</p>".format(**g))
                f.write("</details>")
            if decisions is not None:
                d = decisions[i - 1]
                f.write("<details><summary>查看标注结果和来源</summary>")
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
    if args.early_limit < 1 or (args.early_limit != 1 and args.routing != "hybrid"):
        raise ValueError("--early-limit must be positive and is configurable only for --routing hybrid")
    # A bad or missing camera must not leave a half-written plan behind.
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        stage = Path(tmp) / "plan"
        plan = _prepare_plan(args, folder, stage, work)
        stage.rename(work)
    if plan.get("skipped_references"):
        print("Skipped candidate comparisons:", dict(Counter(
            r["reason"] for r in plan["skipped_references"])))
    print("Planned {windows} windows, {comparisons} comparisons: {rule} rule, {vlm} VLM, {skip} skipped."
          " {requests} requests including controls. No network calls.".format(**plan["budget"]))
    if plan["budget"].get("skip_reasons"):
        print("Skipped:", plan["budget"]["skip_reasons"])
    if "vlm_reasons" in plan["budget"]:
        print("VLM comparisons per trajectory: up to {} early + 1 middle/near. Distinct VLM windows: {}".format(
            plan["hybrid"].get("early_limit", 1), plan["budget"]["vlm_windows"]))
        print("VLM by phase:", {k: n for k, n in plan["budget"]["by_phase"].items() if k.endswith("_vlm")})
        print("VLM reasons:", plan["budget"]["vlm_reasons"])
    print("Review:", work / "preview.html")
    return plan


def _route_and_mark(jobs, hybrid, reader, lookup, work, skipped, mark):
    """Retry selection on the remaining comparisons if a marker cannot be drawn."""
    while jobs:
        if hybrid:
            for job, g in zip(jobs, route_plan(jobs, hybrid)):
                job["geometry"] = g
        if not mark:
            break
        failed = set()
        for job in jobs:
            if route_of(job) != "vlm" or "reference" in job:
                continue
            a, b = job["a"], job["b"]
            w = lookup[job["window_id"]]
            main = job["frames"]["0"][0]
            try:
                points = reader.projected_points(w, [a, b])
                ref = render_reference(_load_image(work, main), *points)
            except (ProjectionError, MarkerError) as exc:
                failed.add(job["id"])
                skipped.append({"window_id": job["window_id"], "a": a, "b": b, "reason": exc.code})
                continue
            job["reference"] = {
                "sha256": _store_url(work / "frames", ref), "main_sha256": main,
                "marker_ids": [a, b], "pixel_xy": [[float(x), float(y)] for x, y in points],
            }
        if not failed:
            break
        jobs = [job for job in jobs if job["id"] not in failed]
    return jobs


def _prepare_plan(args, folder, work, final_dir):
    manifest, episodes, windows, fp = original(folder)
    version = V2_HYBRID_VERSION if args.routing == "hybrid-v2" else HYBRID_PLAN_VERSION
    hybrid = hybrid_config(manifest, version, early_limit=args.early_limit) if args.routing != "vlm" else None
    targets = _targets(manifest)
    lookup = {w["window_id"]: w for w in windows}
    jobs = []
    skipped = []
    with FrameReader(folder, args.review_html) as reader:
        # Whole-task splitting must retain ownership even when an episode's
        # windows were filtered out, sampled out or fall outside --splits.
        episode_tasks = {}
        for w in windows:
            key = w["source_id"] + ":" + w["trajectory_id"]
            if key not in episode_tasks:
                episode_tasks[key] = reader.info(w)["task"]
        groups, audit = _candidates(reader, windows, episodes, targets, args)
        if not groups:
            raise ValueError("No comparable windows. Check scene catalogs and filters: {}".format(dict(audit)))
        work.mkdir(parents=True)
        (work / "frames").mkdir()
        for task in sorted(groups):
            if hybrid and "early_ratio" in hybrid and 0 < args.limit_per_task < len(groups[task]):
                rows = _pilot(groups[task], args.limit_per_task, args.seed, reader, lookup, targets, hybrid)
            else:
                rows = _sample(groups[task], args.limit_per_task, args.seed)
            print("{}: selected {} of {} windows".format(task, len(rows), len(groups[task])), flush=True)
            for r in sorted(rows, key=lambda x: x["window_id"]):
                w = lookup[r["window_id"]]
                if "start_context" not in r:
                    r["start_context"] = reader.start_context(w)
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
                    job = dict(r, id=key, a=a, b=b, prompt_a=catalog[a], prompt_b=catalog[b], frames=frames,
                               inventory=inventory)
                    jobs.append(job)
        jobs = _route_and_mark(jobs, hybrid, reader, lookup, work, skipped, args.mark_candidates)
    if not jobs:
        raise ValueError("No usable comparisons. Check camera projection and marker spacing: {}".format(
            dict(Counter(r["reason"] for r in skipped))))
    modes = ["motion"] + (["reverse"] if args.reverse_check else []) + (["start"] if args.start_control else [])
    plan = {"version": VERSION, "source": relative(folder, final_dir), "source_fingerprint": fp, "seed": args.seed,
            "media": "review_html" if args.review_html else "hdf5", "catalog_targets": targets,
            "splits": args.splits, "limit_per_task": args.limit_per_task, "excluded": dict(audit),
            "episode_tasks": episode_tasks, "scene_inventory": True, "modes": modes, "jobs": jobs}
    if args.mark_candidates:
        plan.update(mark_candidates=True, skipped_references=skipped)
    if hybrid:
        plan["version"] = version
        plan["hybrid"] = hybrid
    plan.update(routing="hybrid" if hybrid else "vlm", budget=budget(plan))
    write_review(work, plan)
    write_json(work / "plan.json", plan)
    return plan
