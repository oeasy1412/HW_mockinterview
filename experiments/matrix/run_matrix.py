"""run_matrix.py —— 多因素实验矩阵 runner（3 切分配置 × 4 带宽 × 2 设备 = 24 cell）。
一切命令经 server:9300 控制通道下发（server 按 target 中继）；--dry-run 零网络打印执行计划自测。"""

from __future__ import annotations
import argparse
import asyncio
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.matrix.ctrl import (  # noqa: E402
    begin_run_cmd, clear_payload, end_run_cmd, load_net_profile,
    send_cmd, weaknet_payload,
)
from experiments.profiles.profile_common import make_run_id, now_iso_utc  # noqa: E402

TIERS = {"manual_L3": "L3", "manual_L0": "L0"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Part B 实验矩阵 runner（24 cell）")
    ap.add_argument("--plan", required=True, help="plan CSV（cell_id,tier,bw_profile,client_device,duration_s,repeats）")
    ap.add_argument("--server", default="ws://192.168.50.1:9300", help="控制通道（统一入口）")
    ap.add_argument("--health", default="http://192.168.50.1:10300/healthz")
    ap.add_argument("--results", default="experiments/results")
    ap.add_argument("--bw-dir", default="configs/profiles")
    ap.add_argument("--params", default="common/costmodel/params.toml",
                    help="static_opt 求解用的成本参数（params_current）")
    ap.add_argument("--client-cmd",
                    default=r"D:\mockinterview\.venv\Scripts\python.exe -m client",
                    help="本地启动 client 的命令（--config 自动追加）；置空串=不本地启动"
                         "（真双机：外部已启 client，配 --no-device-limit）")
    ap.add_argument("--client-config", default="configs/client_baseline.toml",
                    help="client 基础配置（scene 经 MOCKINTERV_SCENE 环境变量覆盖，非改此文件）")
    ap.add_argument("--scenes-dir", default="experiments/assets/scenes")
    ap.add_argument("--device-cores", type=int, default=4,
                    help="weak 档客户端 CPU 亲和核数")
    ap.add_argument("--no-device-limit", action="store_true",
                    help="跳过 weak 档核数限制（真双机 strong 档跑在强 PC 时用）")
    ap.add_argument("--between-cells", type=float, default=15.0, help="cell 间回稳间隔 s")
    ap.add_argument("--only", help="cell_id 正则过滤")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def read_plan(path: Path, only: str | None) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"ERROR: plan 不存在: {path}")
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if not row.get("cell_id"):
                continue
            if only and not re.search(only, row["cell_id"]):
                continue
            rows.append({
                "cell_id": row["cell_id"].strip(),
                "tier": row["tier"].strip(),
                "bw_profile": row["bw_profile"].strip(),
                "client_device": row["client_device"].strip(),
                "scene": (row.get("scene") or "").strip(),
                "duration_s": float(row.get("duration_s") or 180),
                "repeats": int(row.get("repeats") or 1),
                "_line": i + 2,
            })
    if not rows:
        raise SystemExit(f"ERROR: plan 无有效行: {path}（--only={only!r} 滤空？）")
    return rows


def check_health(url: str) -> None:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if r.status != 200:
                raise SystemExit(f"ERROR: healthz {url} → HTTP {r.status}（阻断跑批）")
    except Exception as e:
        raise SystemExit(f"ERROR: healthz {url} 不可达（{e}）——先启动 server（scripts\\start_server.ps1）")


async def check_telemetry(server: str) -> bool:
    """server:9300 同机 :9301 遥测口软校验（2s 内有事件=client 在线）；失败 WARN 不阻断。"""
    tel_uri = server.replace(":9300", ":9301")
    try:
        import websockets
        async with websockets.connect(tel_uri, open_timeout=2, close_timeout=1) as ws:
            await asyncio.wait_for(ws.recv(), 2)
        return True
    except Exception as e:
        print(f"[matrix] WARN: 遥测流 {tel_uri} 无事件（{type(e).__name__}）——client 可能不在线", file=sys.stderr)
        return False


def static_opt_placement(params_path: Path, bw_mbps: float) -> dict:
    """离线 min-cut 解一次 → SET_PLACEMENT patch（不依赖在线决策器）。"""
    from common.costmodel.params import load_params
    from common.costmodel.solver import MonitorSnapshot, solve_min_cut
    params = load_params(params_path)
    sol = solve_min_cut(MonitorSnapshot(bw_ewma_mbps=bw_mbps), params)
    patch = {}
    for branch, bp in sol.branches.items():
        if branch == "pose":
            tier = "c1" if bp.side == "client" else "c2"
            extra = {"fps": 30 if bp.side == "client" else 15, "preset": "640x480"}
        elif branch == "asr":
            tier = "zipformer-zh-14M-int8" if bp.side == "client" else "paraformer-large-int8"
            extra = {}
        else:
            tier, extra = "laya-322M", {}
        patch[branch] = {"side": bp.side, "tier": tier, "params": extra}
    return {"patch": patch, "solution": sol, "params_version": params.meta.source_run_id}


SCENE_REQUIRED_KEYS = ("name", "duration_s", "video_source", "audio_source", "pose_tier")


def load_scene(path: Path) -> dict:
    """场景 TOML → dict（与 run_baseline.load_scene 同一校验口径，缺键即报错）。"""
    from common.util.config import load_toml
    data = load_toml(path)
    for key in SCENE_REQUIRED_KEYS:
        if key not in data:
            raise SystemExit(f"ERROR: 场景 {path} 缺键 {key}")
    return data


def scene_toml_path(scenes_dir: Path, name: str) -> Path:
    """场景名 → scenes 目录下 toml 路径（注入走 MOCKINTERV_SCENE 环境变量机制）。"""
    return scenes_dir / f"{name}.toml"


def apply_device_limit(pid: int, cores: int) -> str:
    """weak 档设备模拟：把 client 进程限制到前 cores 个核；失败返回原因串（不抛错）。"""
    try:
        import psutil
        proc = psutil.Process(pid)
        proc.cpu_affinity(list(range(max(1, cores))))
        return f"affinity({cores}核)"
    except Exception as e:
        return f"affinity_failed({type(e).__name__}: {e})"


async def run_cell(server_uri: str, cell: dict, rep: int, session_dir: Path,
                   args: argparse.Namespace, epoch_box: list[int]) -> dict:
    """单 cell 执行：BEGIN → 放置 → 注入 → 等待 → 清除 → END。返回 cell 记录。
    控制命令全部走一次性连接（send_cmd）——常驻会话在 180s cell 窗口会被 keepalive 判死。"""
    commands: list[dict] = []      # 命令留痕（原 ControlSession.log 职责，随一次性化移到本地）
    applied_ms: list[float] = []

    async def _send(cmd: str, payload: dict, *, wait_resp: bool = True) -> dict | None:
        """单条命令 = 单次连接；resp 里带 applied_ms 就顺手收集（ACK 计时口径不变）。"""
        try:
            resp = await send_cmd(server_uri, cmd, payload)
        except Exception as e:
            print(f"[ctrl] WARN {cmd} 连接失败: {type(e).__name__}: {e}", file=sys.stderr)
            resp = None
        commands.append({"cmd": cmd, "payload": payload, "resp": resp})
        if resp is not None:
            applied = resp.get("applied_ms")
            if applied is None and isinstance(resp.get("payload"), dict):
                applied = resp["payload"].get("applied_ms")
            if applied is not None:
                applied_ms.append(float(applied))
        return resp

    cell_id = cell["cell_id"] if cell["repeats"] <= 1 else f"{cell['cell_id']}-r{rep}"
    run_id = f"{make_run_id('cell')}_{cell_id}"
    cell_dir = session_dir / run_id
    cell_dir.mkdir(parents=True, exist_ok=True)
    bw_mbps = 1000.0 if cell["bw_profile"] == "net_open" \
        else float(load_net_profile(cell["bw_profile"], args.bw_dir).get("rate_mbps", 0))
    record = {"run_id": run_id, "cell_id": cell_id, "tier": cell["tier"],
              "bw_profile": cell["bw_profile"], "bw_target_mbps": bw_mbps,
              "device": cell["client_device"], "scene": cell["scene"],
              "wall_start": now_iso_utc()}

    # ---- 场景解析 + 本地 client 启动（MOCKINTERV_SCENE 注入）+ weak 档核数限制 ----
    client_proc = None
    scene_path: Path | None = None
    if cell["scene"]:
        scene_path = scene_toml_path(Path(args.scenes_dir), cell["scene"])
        if not scene_path.is_file():
            raise SystemExit(f"ERROR: 场景 toml 不存在: {scene_path}（plan 第 {cell['_line']} 行）")
        record["scene_pose_tier"] = load_scene(scene_path).get("pose_tier")
    if args.client_cmd:
        cmd = args.client_cmd.split() + ["--config", str(Path(args.client_config))]
        env = {**os.environ, "MOCKINTERV_PROFILE": "1", "MOCKINTERV_RUN_ID": run_id}
        if scene_path is not None:
            env["MOCKINTERV_SCENE"] = str(scene_path.resolve())
            env["MOCKINTERV_SCENE_NAME"] = cell["scene"]
        client_proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env)
        if cell["client_device"] == "weak" and not args.no_device_limit:
            record["device_effective"] = apply_device_limit(client_proc.pid, args.device_cores)
        else:
            record["device_effective"] = "不限(--no-device-limit)" if args.no_device_limit else "不限"
        print(f"[matrix] {cell_id}: client pid={client_proc.pid} scene={cell['scene'] or 'null'} "
              f"device_effective={record['device_effective']}")
    else:
        # 真双机：client 外部已启，runner 不经手进程 → 无法亲和限核，如实记录
        record["device_effective"] = "external(未限核)"

    await begin_run_cmd(server_uri, run_id, cell_id)

    if cell["tier"] == "static_opt":
        sol = static_opt_placement(Path(args.params), bw_mbps)
        epoch_box[0] += 1
        payload = {"epoch": epoch_box[0], "patch": sol["patch"],
                   "reason": "EV_MANUAL", "origin_ts_ms": time.monotonic() * 1000.0}
        resp = await _send("SET_PLACEMENT", payload)
        record["placement"] = {b: v["side"] for b, v in sol["patch"].items()}
        record["params_version"] = sol["params_version"]
        print(f"[matrix] {cell_id}: SET_PLACEMENT epoch={epoch_box[0]} "
              f"placement={record['placement']} resp={bool(resp)}")
    elif cell["tier"] in TIERS:
        await _send("FORCE_TIER", {"tier": TIERS[cell["tier"]],
                                     "ttl_s": cell["duration_s"] + 30})
        print(f"[matrix] {cell_id}: FORCE_TIER {TIERS[cell['tier']]}")
    else:
        raise SystemExit(f"ERROR: 未知 tier {cell['tier']!r}（plan 第 {cell['_line']} 行）")

    if cell["bw_profile"] != "net_open":
        prof = load_net_profile(cell["bw_profile"], args.bw_dir)
        await _send("INJECT_WEAK_NET",
                      weaknet_payload(prof, ttl_s=cell["duration_s"] + 20))
        print(f"[matrix] {cell_id}: INJECT_WEAK_NET {cell['bw_profile']} "
              f"({prof.get('rate_mbps')}Mbps/{prof.get('latency_ms')}ms)")

    print(f"[matrix] {cell_id}: 采集 {cell['duration_s']:.0f}s ...")
    await asyncio.sleep(cell["duration_s"])

    await _send("INJECT_WEAK_NET", clear_payload())  # 显式清除（rate 0 → shaper.clear）
    if client_proc is not None:
        client_proc.terminate()  # 每 cell 独立 client 进程：采集结束即回收
        try:
            client_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            client_proc.kill()
    record["applied_ms"] = applied_ms[:]
    (cell_dir / "notes.json").write_text(
        json.dumps({"commands": commands, "record": record}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (cell_dir / "config_snapshot.toml").write_text(
        "\n".join(f"{k} = {json.dumps(v, ensure_ascii=False)}"
                  for k, v in record.items() if k != "applied_ms") + "\n",
        encoding="utf-8")
    await end_run_cmd(server_uri, run_id)
    print(f"[matrix] {cell_id}: END_RUN")
    return record


async def amain(args: argparse.Namespace) -> int:
    plan = read_plan(Path(args.plan), args.only)
    if args.dry_run or os.environ.get("MOCKINTERV_DRY_RUN") == "1":
        print(f"== DRY_RUN：{len(plan)} cell 执行计划（plan={args.plan}）==")
        for cell in plan:
            bw = "不限" if cell["bw_profile"] == "net_open" else cell["bw_profile"]
            if args.client_cmd:
                dev_eff = f"affinity({args.device_cores}核)" \
                    if cell["client_device"] == "weak" and not args.no_device_limit else \
                    ("不限(--no-device-limit)" if args.no_device_limit else "不限")
            else:
                dev_eff = "external(未限核)"
            line = (f"  {cell['cell_id']:<16} tier={cell['tier']:<10} bw={bw:<9} "
                    f"dev={cell['client_device']:<6} scene={cell['scene'] or 'null_scene':<16} "
                    f"dev_eff={dev_eff:<24} {cell['duration_s']:.0f}s ×{cell['repeats']}")
            if cell["tier"] == "static_opt":
                try:
                    bw_mbps = 1000.0 if cell["bw_profile"] == "net_open" else float(
                        load_net_profile(cell["bw_profile"], args.bw_dir).get("rate_mbps", 0))
                    sol = static_opt_placement(Path(args.params), bw_mbps)
                    line += (f"  → min-cut: "
                             f"{ {b: v['side'] for b, v in sol['patch'].items()} }")
                except Exception as e:
                    line += f"  → min-cut 求解失败: {e}"
            print(line)
        print(f"== 预计总时长 ≈ {sum(c['duration_s'] * c['repeats'] for c in plan) / 60:.0f} min"
              f"（不含 between-cells）==")
        return 0

    check_health(args.health)
    await check_telemetry(args.server)
    session_dir = Path(args.results) / make_run_id("matrix")
    session_dir.mkdir(parents=True, exist_ok=True)
    epoch_box = [0]
    records = []
    for cell in plan:
        for rep in range(1, cell["repeats"] + 1):
            records.append(await run_cell(args.server, cell, rep, session_dir, args, epoch_box))
            if args.between_cells > 0:
                print(f"[matrix] 回稳等待 {args.between_cells}s ...")
                await asyncio.sleep(args.between_cells)
    idx_path = session_dir / "cells_index.csv"
    with idx_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "cell_id", "tier", "bw_profile",
                                          "bw_target_mbps", "device", "scene",
                                          "device_effective", "wall_start"])
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(f"[matrix] 会话完成：{len(records)} cell → {session_dir}")
    print(f"[matrix] 汇总：...\\python.exe experiments\\matrix\\summarize.py --session {session_dir}")
    return 0



def main() -> None:
    args = parse_args()
    raise SystemExit(asyncio.run(amain(args)))


if __name__ == "__main__":
    main()
