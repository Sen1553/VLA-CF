"""Self-contained review of paired CF19 replays. No HDF5 or simulator access."""

from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import median

import numpy as np

from eval.layout_plan import _bearing, _bin, _BINS
from eval.visualize_pick_windows import _jpeg
from pick_scorer.common import write_json


def _angles(frame, targets):
    names = frame["object_names"].astype(str).tolist()
    goals, endpoints = frame["goals"], frame["endpoint"]
    if (len(names) != len(set(names)) or len(targets) != 2 or len(set(targets)) != 2
            or goals.shape != (2, len(names), 3) or endpoints.shape != (2, 3)
            or not np.isfinite(goals).all() or not np.isfinite(endpoints).all()):
        raise ValueError("Invalid paired goal geometry")
    result = []
    for target in targets:
        i = names.index(target)
        directions = [_bearing(pos[i], end) for pos, end in zip(goals, endpoints)]
        if None in directions:
            raise ValueError("Undefined XY direction for " + target)
        a, b = directions
        result.append((a, b, abs((b - a + 180) % 360 - 180)))
    return result


def _card(frame, row, receipt, angles):
    alt = receipt["alternative"]
    lines = []
    for label, target, prompt, (a, b, change) in zip("AB", alt["targets"], alt["prompts"], angles):
        lines.append(f'<p><b>{label}</b> {escape(prompt)}<br><small>{escape(target)} · '
                     f'{a:+.1f}° → {b:+.1f}° · 夹角 {change:.1f}°</small></p>')
    pictures = []
    for camera, key in (("主相机", "image"), ("腕部相机", "wrist_image")):
        views = frame[key]
        if views.shape[:1] != (2,):
            raise ValueError("Expected both camera frames")
        for layout, rgb in zip(("原始", "交换后"), views):
            label = camera + " · " + layout
            pictures.append(f'<figure><figcaption>{label}</figcaption>'
                            f'<img loading="lazy" width="{rgb.shape[1]}" height="{rgb.shape[0]}" '
                            f'alt="{label}" src="{_jpeg(rgb)}"></figure>')
    diagnostics = receipt["diagnostics"]["swap"]
    pixels = " / ".join(str(int(diagnostics["visible_pixels"][t])) for t in alt["targets"])
    return (f'<article><small>{escape(row["window_id"])} · 第 {int(row["window_start"])} 步</small>'
            + "".join(lines) + '<div class="views">' + "".join(pictures) + '</div>'
            + f'<small>交换后 A / B 可见像素 {pixels} · 最大漂移 {diagnostics["max_motion_m"] * 1000:.2f} mm'
            + f' · 末端最大误差 {diagnostics["max_eef_error_m"] * 1000:.3f} mm</small></article>')


def _counts(cases):
    states = set()
    counts, failures, skipped = Counter(), Counter(), Counter()
    for row, rec in cases:
        if rec is None:
            counts["pending"] += 1
            continue
        status = rec["status"]
        if status not in ("complete", "skipped"):
            raise ValueError("Invalid replay status")
        counts[status] += 1
        failures.update(rec["reasons"])
        if status == "skipped":
            skipped.update(rec["reasons"])
        else:
            states.add(row["split_group_id"])
            counts["retried"] += bool(rec["reasons"])
    done = len(cases) - counts["pending"]
    return dict(planned=len(cases), complete=counts["complete"], skipped=counts["skipped"],
                pending=counts["pending"], initial_states=len(states), accepted_after_retry=counts["retried"],
                acceptance_rate=counts["complete"] / done if done else None,
                failed_alternatives=dict(failures), skipped_alternatives=dict(skipped))


def _directions(measured, train):
    before, after, stats = {}, {}, {}
    for target in sorted(set(train) | set(measured)):
        triples = measured.get(target, [])
        src = Counter(_bin(a) for a, _, _ in triples)
        dst = Counter(_bin(b) for _, b, _ in triples)
        before[target] = [src[i] for i in range(_BINS)]
        after[target] = [dst[i] for i in range(_BINS)]
        baseline = train.get(target, [0] * _BINS)
        stats[target] = dict(count=len(triples), changed_directions=sum(_bin(a) != _bin(b) for a, b, _ in triples),
                             median_angle_deg=median(v[2] for v in triples) if triples else None,
                             original_positive_y=sum(0 < a < 180 for a, _, _ in triples),
                             accepted_positive_y=sum(0 < b < 180 for _, b, _ in triples),
                             train_bins=sum(v > 0 for v in baseline),
                             new_bins=[i for i in range(_BINS) if not baseline[i] and dst[i]])
    changes = [d for group in measured.values() for _, _, d in group]
    return dict(direction_count=len(changes), changed_directions=sum(r["changed_directions"] for r in stats.values()),
                median_angle_deg=median(changes) if changes else None, direction_stats=stats,
                original_direction_histogram=before, accepted_direction_histogram=after,
                new_target_bins=sum(len(v["new_bins"]) for v in stats.values()))


def _quality(cases):
    replayed = [r["diagnostics"] for _, r in cases if r and r["status"] == "complete"]
    if not replayed:
        return None
    both = [d[key] for d in replayed for key in ("original", "swap")]
    return dict(min_visible_pixels=min(int(n) for d in both for n in d["visible_pixels"].values()),
                max_motion_m=max(float(d["max_motion_m"]) for d in both),
                max_eef_error_m=max(float(d["max_eef_error_m"]) for d in both))


def _reasons(counts):
    return " · ".join(f"{escape(k)} × {n}" for k, n in sorted(counts.items())) or "—"


_HEADER = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CF19 · 训练布局回放审核</title>
<style>
body{margin:0 auto;max-width:1120px;padding:3vw;color:#193541;background:#f3f6f6;
font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3{line-height:1.3}h2{margin-top:2em}a,b,summary{color:#006658}
small,figcaption{color:#50636a}
header,article,.scroll{padding:18px;background:white;border-radius:12px;margin-bottom:16px}
header{background:#163440;color:white}header b{color:#79e0cb;font-size:22px}
table{border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:7px 10px;
text-align:right;border-bottom:1px solid #dfe8e8}td:first-child,th:first-child{text-align:left}
th{font-size:13px;background:#eef3f5}td:last-child.left{text-align:left;white-space:normal}
tr:hover{background:#f5f9fa}.scroll{overflow:auto}.views{display:grid;
grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}figure{margin:0}img{width:100%;height:auto;border-radius:6px}
article{overflow-wrap:anywhere}mark{background:#c9f4e3;color:#03503f;border-radius:4px;padding:2px}
@media(max-width:700px){.views{grid-template-columns:repeat(2,minmax(0,1fr))}h1{font-size:24px}}
</style><body id="top">"""


def _page(s, cards):
    mode = "试跑" if s["mode"] == "pilot" else "全量"
    yield _HEADER
    yield (f'<header>CF19　/　训练集　/　{mode}<h1>布局交换回放审核</h1>'
           f'<b>{s["complete"]} / {s["planned"]}</b> 个窗口通过　·　'
           f'{s["skipped"]} 个跳过　·　{s["pending"]} 个待运行　·　'
           f'覆盖 {s["confirmed_task_count"]} 个任务，{s["initial_states"]} 组初态</header>')
    q = s["quality"]
    if q:
        yield (f'<p>已回放窗口通过率 {s["acceptance_rate"]:.1%}。通过窗口的两种布局中，'
               f'单个目标最少可见 {q["min_visible_pixels"]} 像素，最大漂移 {q["max_motion_m"] * 1000:.2f} mm，'
               f'末端最大误差 {q["max_eef_error_m"] * 1000:.3f} mm。</p>')
    yield ('<h2>任务进度</h2><p>候选窗口已通过训练集、接触前阶段和角度筛选。'
           '失败次数按备选布局累计，包括重试后通过的窗口。点击任务名查看样例。</p>'
           '<div class="scroll"><table><tr><th>任务</th><th>候选</th><th>计划</th><th>通过</th>'
           '<th>跳过</th><th>待运行</th><th>通过初态</th><th>布局失败原因</th></tr>')
    for i, (task, r) in enumerate(s["tasks"].items()):
        name = escape(task.split("-", 1)[0].replace("libero_cf_", ""))
        link = f'<a href="#task{i}">{name}</a>' if cards.get(task) else name
        yield (f'<tr><td>{link}</td><td>{r["eligible"]}</td><td>{r["planned"]}</td><td>{r["complete"]}</td>'
               f'<td>{r["skipped"]}</td><td>{r["pending"]}</td><td>{r["initial_states"]}</td>'
               f'<td class="left">{_reasons(r["failed_alternatives"])}</td></tr>')
    yield '</table></div>'
    yield (f'<h2>实际方向覆盖</h2><p>通过的每个窗口对应两条指令。{s["direction_count"]} 条指令中，'
           f'{s["changed_directions"]} 条在交换后改变方向区间，新增 {s["new_target_bins"]} 个物体与方向组合。</p>'
           '<p>按物体实例名汇总。各列显示本次通过窗口的原始 → 交换后数量。'
           '角度从五步动作末端指向查询时的目标，从 +X 逆时针计算，每格 45°。'
           '<mark>绿色</mark> 表示原训练标签未覆盖的区间。正 Y 按实际坐标统计。</p>'
           '<div class="scroll"><table><tr><th>物体</th><th>正 Y</th><th>夹角中位数</th>'
           + ''.join(f'<th>{angle:g}°</th>' for angle in s["bin_centers_deg"]) + '</tr>')
    for key, r in s["direction_stats"].items():
        if not r["count"]:
            continue
        yield (f'<tr><td>{escape(key)}</td><td>{r["original_positive_y"]} → {r["accepted_positive_y"]}</td>'
               f'<td>{r["median_angle_deg"]:.1f}°</td>')
        for i, (a, b) in enumerate(zip(s["original_direction_histogram"][key], s["accepted_direction_histogram"][key])):
            label = f'{a} → {b}' if a or b else '—'
            yield f'<td><mark>{label}</mark></td>' if i in r["new_bins"] else f'<td>{label}</td>'
        yield '</tr>'
    yield '</table></div>'
    if cards:
        yield ('<h2>配对画面</h2><p>每个任务优先展示不同初态。请核对两条指令在两组画面中是否都能定位到唯一目标，'
               '同时检查支撑、遮挡和穿插。画面为 JPEG 预览。</p>')
    for i, task in enumerate(s["tasks"]):
        if cards.get(task):
            yield f'<h3 id="task{i}">{escape(Path(task).stem.replace("_", " "))}</h3>'
            yield from cards[task]
            yield '<a href="#top">返回任务进度 ↑</a>'
    yield '</body></html>'


def report(work_dir, plan, cases, *, preview_per_task=6):
    """Measure every completed pair from its actual arrays, including fallback swaps."""
    root = Path(work_dir).resolve()
    cases = list(cases)
    if type(preview_per_task) is not int or preview_per_task < 0:
        raise ValueError("Expected a nonnegative preview count")
    if [row for row, _ in cases] != plan["rows"]:
        raise ValueError("Expected all planned windows, including pending entries")
    tasks, cards, measured = {}, defaultdict(list), defaultdict(list)
    summary = plan["summary"]
    by_task = defaultdict(list)
    for row, rec in cases:
        by_task[row["task_key"]].append((row, rec))
    if not set(by_task).issubset(summary["tasks"]):
        raise ValueError("Unplanned task in review")
    for task, info in sorted(summary["tasks"].items()):
        group = by_task[task]
        tasks[task] = dict(_counts(group), eligible=info["eligible"], rejected=info["rejected"])
        seen = Counter()
        complete = []
        for row, rec in group:
            if rec and rec["status"] == "complete":
                key = row["split_group_id"]
                complete.append((seen[key], row, rec))
                seen[key] += 1
        for i, (_, row, rec) in enumerate(sorted(complete, key=lambda item: item[0])):
            path = (root / rec["frame"]).resolve()
            if root not in path.parents or path.suffix != ".npz":
                raise ValueError("Invalid layout frame path")
            targets = rec["alternative"]["targets"]
            with np.load(path, allow_pickle=False) as frame:
                angles = _angles(frame, targets)
                for target, triple in zip(targets, angles):
                    measured[target].append(triple)
                if i < preview_per_task:
                    cards[task].append(_card(frame, row, rec, angles))
    stats = dict(_counts(cases), mode=plan["mode"], tasks=tasks, eligible=summary["eligible"], quality=_quality(cases),
                 confirmed_task_count=sum(t["complete"] > 0 for t in tasks.values()),
                 preview_per_task=preview_per_task, bin_centers_deg=summary["bin_centers_deg"],
                 train_direction_histogram=summary["train_direction_histogram"],
                 proposed_direction_histogram=summary["proposed_direction_histogram"])
    stats.update(_directions(measured, stats["train_direction_histogram"]))
    tmp = root / "review.html.tmp"
    tmp.write_text("\n".join(_page(stats, cards)), encoding="utf-8")
    tmp.replace(root / "review.html")
    write_json(root / "summary.json", stats)
    print("Layouts: {complete}/{planned} accepted, {skipped} skipped, {pending} pending. "
          "Changed sectors: {changed_directions}/{direction_count}. New target sectors: {new_target_bins}.".format(**stats))
    return stats
