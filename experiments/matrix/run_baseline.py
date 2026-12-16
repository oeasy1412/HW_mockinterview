"""run_baseline.py —— 单机基线 runner（L3 全本地）：启动 client→防假跑探测→聚合 summary.csv→index 行。
--dry-run 生成假 telemetry 走同一聚合路径自测（MOCKINTERV_DRY_RUN=1 等价）。"""

from __future__ import annotations

import argparse
import asyncio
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

# segment 名 → (遥测 kind, unit, budget_ms)；budget=None = 链路内部段不判定
# 端到端预算：姿态 300ms、语音首字/评分 1000ms；内部段：语音解码 50ms、界面渲染 16.7ms（60fps 单帧）
SEGMENTS = [
    ("pose", "full", "fault.pose_e2e_ms", "frame", 300),
    ("pose", "infer", "pose.infer_ms", "frame", None),
    ("pose", "pack", "fault.pose_pack_us", "frame", None),
    ("asr", "first_partial", "fault.asr_first_partial_ms", "sentence", 1000),
    ("asr", "decode", "fault.asr_decode_ms", "sentence", 50),
    ("score", "e2e", "fault.score_e2e_ms", "sentence", 1000),
    ("score", "infer", "score.infer_ms", "sentence", None),
    ("ui", "render", "fault.ui_render_ms", "frame", 16.7),
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Part A 基线 runner（L3 全本地，9 场景）")
    ap.add_argument("--scene", action="append", required=True,
                    help="场景 TOML（可多次=顺序跑）")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--client-cmd",
                    default=r"D:\mockinterview\.venv\Scripts\python.exe -m client --config configs\client_baseline.toml")
    ap.add_argument("--ui", default="http://127.0.0.1:8800")
    ap.add_argument("--out", default="experiments/results")
    # 控制通道：默认同 run_matrix（双机部署网关）；单机 exp server 用 ws://127.0.0.1:19300
    # （本机 9300 落在 Hyper-V 保留端口段，必须可配）
    ap.add_argument("--server", default="ws://192.168.50.1:9300",
                    help="控制通道 URI（BEGIN_RUN/END_RUN 落盘轮转；单机 exp 默认 ws://127.0.0.1:19300）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--warmup-s", type=float, default=12.0,
                    help="每场景 UI 就绪后的预热窗秒数（冷启动消化，不计入实验窗；0=关）")
    return ap.parse_args()


def load_scene(path: Path) -> dict:
    from common.util.config import load_toml
    data = load_toml(path)
    for key in ("name", "duration_s", "video_source", "audio_source", "pose_tier"):
        if key not in data:
            raise SystemExit(f"ERROR: 场景 {path} 缺键 {key}")
    return data


def write_summary(run_dir: Path, events: list[dict], scenes: list[str]) -> Path:
    """telemetry 事件 → summary.csv。
    列口径：jitter_ms = 同段端到端延迟的样本标准差（系统抖动度量口径，非网络 RFC 抖动）；
    pose_fps_mean / asr_rtf_mean = 吞吐量均值（kind=pose.fps / asr.rtf），仅填在对应支路行。"""
    by_seg: dict[tuple[str, str], dict[str, list[float]]] = {}
    fps: dict[str, list[float]] = {}   # kind=pose.fps（姿态吞吐，帧/s）
    rtf: dict[str, list[float]] = {}   # kind=asr.rtf（ASR 实时率）
    default_scene = scenes[0] if scenes else "?"
    for ev in events:
        kind = ev.get("kind")
        v = ev.get("value")
        # client 打点（profiler）value={"v": 数值, "scene": 场景}；dry-run/旧事件 value=纯数值；
        # 吞吐 kind 是 hook 的多键 dict（pose.fps→fps；asr.rtf→rtf_last），按 kind 取数值键
        if isinstance(v, dict):
            scene = str(v.get("scene") or ev.get("scene") or default_scene)
            if kind == "pose.fps":
                v = v.get("fps")
            elif kind == "asr.rtf":
                v = v.get("rtf_last")
            elif "v" in v:
                v = v["v"]
            else:
                v = None
        else:
            scene = str(ev.get("scene") or default_scene)
        if isinstance(v, (int, float)):
            if kind == "pose.fps":
                fps.setdefault(scene, []).append(float(v))
            elif kind == "asr.rtf":
                rtf.setdefault(scene, []).append(float(v))
            for branch, seg, k, unit, _budget in SEGMENTS:
                if kind == k:
                    by_seg.setdefault((branch, seg), {}).setdefault(scene, []).append(float(v))
    out = run_dir / "summary.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["branch", "segment", "scene", "unit", "n", "mean_ms", "jitter_ms",
                    "p50_ms", "p90_ms", "p99_ms", "budget_ms", "budget_pass",
                    "pose_fps_mean", "asr_rtf_mean"])
        for branch, seg, _kind, unit, budget in SEGMENTS:
            for scene, vals in sorted(by_seg.get((branch, seg), {}).items()):
                st = stats(vals)
                budget_s = f"{budget:g}" if budget else ""
                mark = "" if not budget else ("✓" if st["p90"] <= budget else "✗")
                # 吞吐量列仅填对应支路（缺失 kind 时留空，兼容旧数据）
                fps_mean = f"{stats(fps[scene])['mean']:g}" if branch == "pose" and fps.get(scene) else ""
                rtf_mean = f"{stats(rtf[scene])['mean']:g}" if branch == "asr" and rtf.get(scene) else ""
                w.writerow([branch, seg, scene, unit, st["n"], st["mean"], st["std"],
                            st["p50"], st["p90"], st["p99"], budget_s, mark, fps_mean, rtf_mean])
    return out


def fake_events(scenes: list[str], per_scene_s: float) -> list[dict]:
    """已知分布的假遥测（联调前自测聚合路径；数值量级取单机基线预期）。"""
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
        emit("pose.fps", [max(0.0, rng.gauss(28, 2)) for _ in range(n_frame // 30)])  # ≈1s 一个采样
        n_sent = int(per_scene_s / 4)  # ≈4s 一句
        emit("asr.rtf", [max(0.05, rng.lognormvariate(math.log(0.3), 0.2))
                         for _ in range(n_sent)])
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


async def run_scenes(args: argparse.Namespace, scenes: list[dict], names: list[str],
                     run_id: str) -> list[Path]:
    """真跑：经控制通道逐场景轮转服务端落盘。
    时序：启动 client → UI 就绪 → 12s 预热（事件落服务端 auto 目录）→
    BEGIN_RUN(run_id=<run_id>_<scene>) → 监视窗 → END_RUN。
    服务端 JsonlWriter 的 run_id 归属 = BEGIN_RUN 显式命令（client 环境变量到不了服务端），
    故数据落 experiments/results/<run_id>_<scene>/（index.csv 主行仍记主 run_id，备注命名规则）。
    返回各场景 telemetry.jsonl 路径（供聚合）。"""
    from experiments.matrix.ctrl import begin_run_cmd, end_run_cmd

    tel_files: list[Path] = []
    # 每场景重启一次 client：MOCKINTERV_SCENE 注入场景源覆盖（与 run_matrix 同一机制）
    for scene_path_str, scene in zip(args.scene, scenes):
        scene_name = str(scene["name"])
        scene_run_id = f"{run_id}_{scene_name}"
        scene_dir = Path(args.out) / scene_run_id
        tel_path = scene_dir / "telemetry.jsonl"
        tel_files.append(tel_path)
        cmd = args.client_cmd.split()
        env = {**os.environ, "MOCKINTERV_PROFILE": "1", "MOCKINTERV_RUN_ID": scene_run_id,
               "MOCKINTERV_SCENE": str(Path(scene_path_str).resolve()),
               "MOCKINTERV_SCENE_NAME": scene_name}
        print(f"[baseline] 启动 client（scene={scene_name}）: {' '.join(cmd)}")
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
                raise SystemExit(f"ERROR: client UI {args.ui} 60s 未就绪（scene={scene_name}）")
            # 12s 预热窗：模型懒加载/首句/编码器冷启动消化；此间事件落服务端 auto
            # 目录（尚未 BEGIN_RUN），不进实验数据——防冷启动污染预算判定
            print(f"[baseline] scene={scene_name} 预热 {args.warmup_s:g}s（冷启动消化，不计入实验窗）...")
            await asyncio.sleep(args.warmup_s)
            await begin_run_cmd(args.server, scene_run_id, scene_name)  # 预热后轮转
            t_scene = time.monotonic()
            watch_s = min(args.duration, float(scene.get("duration_s", args.duration)))
            print(f"[baseline] UI 就绪，scene={scene_name} 采集 {watch_s:.0f}s ...")
            last_size = 0
            # 防假跑监视：盯本场景自己的落盘文件（服务端 BEGIN_RUN 轮转目标）
            while time.monotonic() - t_scene < watch_s:
                await asyncio.sleep(10)
                size = tel_path.stat().st_size if tel_path.exists() else 0
                if size == last_size:
                    print(f"[baseline] WARN: telemetry 10s 未增长（假跑嫌疑；scene={scene_name}）")
                last_size = size
            await asyncio.sleep(2)  # 尾部事件落盘
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            await end_run_cmd(args.server, scene_run_id)  # 服务端 sink 收口（flush + 轮转复位）
            print(f"[baseline] scene={scene_name}: END_RUN")
    return tel_files


def load_telemetry(paths: list[Path], scenes: list[dict], names: list[str]) -> list[dict]:
    """读各场景 jsonl 并补 scene 顶层标签后合并（fault.* 打点信封内已带 scene 则保留，
    聚合端优先信封值；非 fault 事件靠顶层标签归场景行）。"""
    events: list[dict] = []
    for tel_path, scene in zip(paths, scenes):
        if not tel_path.is_file():
            print(f"[baseline] WARN: {tel_path} 不存在（该场景无落盘数据）")
            continue
        with tel_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict) and "_schema" not in ev:
                    ev.setdefault("scene", str(scene["name"]))
                    events.append(ev)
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
        # 遥测落盘布局（真跑）：服务端 sink 按场景轮转，子目录命名规则在此声明供追溯
        "telemetry_layout": ("dry_run 本目录 telemetry.jsonl；真跑 experiments/results/"
                             "<run_id>_<场景名>/telemetry.jsonl（BEGIN_RUN 轮转）"),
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
        events = [ev for ev in events if isinstance(ev, dict)]
    else:
        # 真跑：BEGIN_RUN 轮转各场景独立落盘（telemetry 不再写 runner 自己的 run_dir）
        tel_files = asyncio.run(run_scenes(args, scenes, names, run_id))
        events = load_telemetry(tel_files, scenes, names)

    summary = write_summary(run_dir, events, names)
    append_index(run_id, "baseline", ",".join(names),
                 conclusion=(f"{len(events)} events → summary.csv"
                             + ("" if snapshot["dry_run"] else
                                f"；index 主键=主 run_id，遥测在子目录 "
                                f"experiments/results/<run_id>_<场景名>/telemetry.jsonl"
                                f"（每场景 BEGIN_RUN 轮转，预热 {args.warmup_s:g}s 不计窗）")))
    print(f"[baseline] summary → {summary}")
    print(f"[baseline] index.csv 已追加（kind=baseline）")


if __name__ == "__main__":
    main()
