"""E2.2 run_baseline.py —— Part A 单机基线 runner（L3 全本地形态，04 计划 §4）。

流程：生成 run_id → 写 config_snapshot.toml → Popen 启动 client（env
MOCKINTERV_PROFILE=1、MOCKINTERV_RUN_ID=<run_id>）→ 等 :8800 UI 200 → 每 10s 探测
telemetry.jsonl 增长（防假跑）→ 到时 SIGTERM → 聚合 summary.csv → index.csv 行。

--dry-run：不启动任何进程，生成假 telemetry（已知分布）走同一聚合路径出
summary.csv——聚合逻辑先行自测（§9.3 口径）；MOCKINTERV_DRY_RUN=1 等价。

打点 kind 口径（与 ImplControl 2026-10-12 对齐；schema 冻结故扩展走 fault.* 前缀）：
  pose.full=fault.pose_e2e_ms  pose.infer_ms(schema)  asr.first_partial=fault.asr_first_partial_ms
  asr.decode=fault.asr_decode_ms  score.e2e=fault.score_e2e_ms  ui.render=fault.ui_render_ms

依赖 [EXT-1/2/3] 管线就位后真实可用；此前 --dry-run 可先行验证聚合与预算核查。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.profiles.profile_common import (  # noqa: E402
    append_index, git_rev, host_info, make_run_id, now_iso_utc, stats,
)

# segment 名 → (遥测 kind, unit)；budget 行 = 端到端口径（300ms 预算核查）
SEGMENTS = [
    ("pose", "full", "fault.pose_e2e_ms", "frame", True),
    ("pose", "infer", "pose.infer_ms", "frame", False),
    ("pose", "pack", "fault.pose_pack_us", "frame", False),
    ("asr", "first_partial", "fault.asr_first_partial_ms", "sentence", True),
    ("asr", "decode", "fault.asr_decode_ms", "sentence", False),
    ("score", "e2e", "fault.score_e2e_ms", "sentence", True),
    ("score", "infer", "score.infer_ms", "sentence", False),
    ("ui", "render", "fault.ui_render_ms", "frame", False),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Part A 基线 runner（L3 全本地，9 场景）")
    ap.add_argument("--scene", action="append", required=True,
                    help="场景 TOML（可多次=顺序跑）")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--client-cmd",
                    default=r"D:\mockinterview\.venv\Scripts\python.exe -m client --config configs\client_weak.toml")
    ap.add_argument("--ui", default="http://127.0.0.1:8800")
    ap.add_argument("--out", default="experiments/results")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def load_scene(path: Path) -> dict:
    from common.util.config import load_toml
    data = load_toml(path)
    for key in ("name", "duration_s", "video_source", "audio_source", "pose_tier"):
        if key not in data:
            raise SystemExit(f"ERROR: 场景 {path} 缺键 {key}")
    return data


def write_summary(run_dir: Path, events: list[dict], scenes: list[str]) -> Path:
    """telemetry 事件 → summary.csv（branch,segment,scene,unit,n,p50,p90,p99,budget）。"""
    by_seg: dict[tuple[str, str], dict[str, list[float]]] = {}
    for ev in events:
        for branch, seg, kind, unit, _budget in SEGMENTS:
            if ev.get("kind") == kind:
                v = ev.get("value")
                if isinstance(v, (int, float)):
                    by_seg.setdefault((branch, seg), {}).setdefault(
                        ev.get("scene", scenes[0] if scenes else "?"), []).append(float(v))
    out = run_dir / "summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["branch", "segment", "scene", "unit", "n", "p50_ms", "p90_ms",
                    "p99_ms", "budget_300_pass"])
        for branch, seg, _kind, unit, budget in SEGMENTS:
            for scene, vals in sorted(by_seg.get((branch, seg), {}).items()):
                st = stats(vals)
                mark = ""
                if budget:
                    mark = "✓" if st["p99"] <= 300.0 else "✗"
                w.writerow([branch, seg, scene, unit, st["n"], st["p50"], st["p90"],
                            st["p99"], mark])
    return out


def fake_events(scenes: list[str], per_scene_s: float) -> list[dict]:
    """已知分布的假遥测（联调前自测聚合路径；数值量级取 §4.1 预期）。"""
    rng = random.Random(7)
    events: list[dict] = []
    n_frame = int(per_scene_s * 30)
    for scene in scenes:
        def emit(kind, vals, unit_scene=scene):
            for v in vals:
                events.append({"kind": kind, "value": v, "scene": unit_scene})
        emit("fault.pose_e2e_ms", [max(5, rng.lognormvariate(math.log(24), 0.25))
                                   for _ in range(n_frame)])
        emit("pose.infer_ms", [max(3, rng.lognormvariate(math.log(19), 0.15))
                               for _ in range(n_frame)])
        emit("fault.pose_pack_us", [rng.gauss(6, 1.5) for _ in range(n_frame)])
        n_sent = int(per_scene_s / 4)  # ≈4s 一句
        emit("fault.asr_first_partial_ms", [max(40, rng.lognormvariate(math.log(150), 0.3))
                                            for _ in range(n_sent)])
        emit("fault.asr_decode_ms", [rng.lognormvariate(math.log(30), 0.3)
                                     for _ in range(n_sent * 10)])
        emit("fault.score_e2e_ms", [max(60, rng.lognormvariate(math.log(180), 0.25))
                                    for _ in range(n_sent)])
        emit("score.infer_ms", [rng.lognormvariate(math.log(170), 0.2)
                                for _ in range(n_sent)])
        emit("fault.ui_render_ms", [abs(rng.gauss(4, 1.2)) for _ in range(n_frame)])
    return events


def main() -> None:
    args = parse_args()
    scenes = [load_scene(Path(p)) for p in args.scene]
    names = [s["name"] for s in scenes]
    duration = args.duration
    run_id = make_run_id("baseline")
    run_dir = Path(args.out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    snapshot = {
        "run_id": run_id, "created_utc": now_iso_utc(), "scenes": names,
        "duration_s": duration, "repeat": args.repeat, "git_rev": git_rev(),
        "host": host_info(), "params_base": "common/costmodel/params.toml",
        "dry_run": bool(args.dry_run or os.environ.get("MOCKINTERV_DRY_RUN") == "1"),
    }
    (run_dir / "config_snapshot.toml").write_text(
        "\n".join(f"{k} = {json.dumps(v, ensure_ascii=False)}"
                  for k, v in snapshot.items()) + "\n", encoding="utf-8")
    tel_path = run_dir / "telemetry.jsonl"

    if snapshot["dry_run"]:
        print(f"[baseline] DRY_RUN：合成假 telemetry → {tel_path}")
        events = fake_events(names, duration)
        with tel_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps({"_schema": "telemetry/1", "run_id": run_id,
                                "wall_start_ms": int(time.time() * 1000),
                                "git_rev": snapshot["git_rev"]}) + "\n")
            for ev in events:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    else:
        cmd = args.client_cmd.split()
        env = {**os.environ, "MOCKINTERV_PROFILE": "1", "MOCKINTERV_RUN_ID": run_id}
        print(f"[baseline] 启动 client: {' '.join(cmd)}")
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env)
        try:
            t0 = time.monotonic()
            ready = False
            while time.monotonic() - t0 < 60:
                try:
                    with urllib.request.urlopen(args.ui, timeout=1) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(1)
            if not ready:
                raise SystemExit(f"ERROR: client UI {args.ui} 60s 未就绪")
            print(f"[baseline] UI 就绪，采集 {duration:.0f}s ×{args.repeat} ...")
            last_size = 0
            for scene in scenes:
                t_scene = time.monotonic()
                while time.monotonic() - t_scene < min(duration, float(scene.get("duration_s", duration))):
                    time.sleep(10)
                    size = tel_path.stat().st_size if tel_path.exists() else 0
                    if size == last_size:
                        print(f"[baseline] WARN: telemetry 10s 未增长（假跑嫌疑）")
                    last_size = size
            time.sleep(2)  # 尾部事件落盘
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    events = []
    if tel_path.exists():
        with tel_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "_schema" not in ev:
                    events.append(ev)
    summary = write_summary(run_dir, events, names)
    append_index(run_id, "baseline", ",".join(names),
                 conclusion=f"{len(events)} events → summary.csv")
    print(f"[baseline] summary → {summary}")
    print(f"[baseline] index.csv 已追加（kind=baseline）")


if __name__ == "__main__":
    main()
