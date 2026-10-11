"""E3.1 run_matrix.py —— Part B 实验矩阵 runner（04 计划 §5）。

矩阵：切分 3 配置（manual_L3 / manual_L0 / static_opt）× 带宽 4 档 × 设备 2 = 24 cell。
一切命令经 server:9300 控制通道下发（server 按 target 中继到 client）；
static_opt = 离线 min-cut 解一次 → SET_PLACEMENT 固定（D8：第 4 周承重墙，不依赖在线决策器）。

--dry-run：只打印逐 cell 执行计划退出（含 static_opt 的本地求解结果），零网络——
联调窗口前的自测口径（§9.3：所有 runner 可用 --dry-run 先行自测）。
环境变量 MOCKINTERV_DRY_RUN=1 等价 --dry-run。

用法：
  ...\\python.exe experiments\\matrix\\run_matrix.py ^
      --plan experiments\\matrix\\plan_smoke.csv ^
      --server ws://192.168.50.1:9300 --health http://192.168.50.1:8000/healthz ^
      --results experiments\\results [--dry-run]
"""

from __future__ import annotations
import argparse
import asyncio
import csv
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.matrix.ctrl import (  # noqa: E402
    ControlSession, clear_payload, load_net_profile, weaknet_payload,
)
from experiments.profiles.profile_common import make_run_id, now_iso_utc  # noqa: E402

TIERS = {"manual_L3": "L3", "manual_L0": "L0"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Part B 实验矩阵 runner（24 cell）")
    ap.add_argument("--plan", required=True, help="plan CSV（cell_id,tier,bw_profile,client_device,duration_s,repeats）")
    ap.add_argument("--server", default="ws://192.168.50.1:9300", help="控制通道（统一入口）")
    ap.add_argument("--health", default="http://192.168.50.1:8000/healthz")
    ap.add_argument("--results", default="experiments/results")
    ap.add_argument("--bw-dir", default="configs/profiles")
    ap.add_argument("--params", default="common/costmodel/params.toml",
                    help="static_opt 求解用的成本参数（params_current）")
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
    """离线 min-cut 解一次（EXT-5）→ SET_PLACEMENT patch。求解器档位映射：
    pose client→c1@30fps / server→c2@15fps；asr client→zipformer / server→paraformer
    （C1 耦合，params.toml 注释口径）；score 两端→laya-322M。"""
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


async def run_cell(cs: ControlSession, cell: dict, rep: int, session_dir: Path,
                   args: argparse.Namespace, epoch_box: list[int]) -> dict:
    """单 cell 执行：BEGIN → 放置 → 注入 → 等待 → 清除 → END。返回 cell 记录。"""
    cell_id = cell["cell_id"] if cell["repeats"] <= 1 else f"{cell['cell_id']}-r{rep}"
    run_id = f"{make_run_id('cell')}_{cell_id}"
    bw_mbps = 1000.0 if cell["bw_profile"] == "net_open" \
        else float(load_net_profile(cell["bw_profile"], args.bw_dir).get("rate_mbps", 0))
    record = {"run_id": run_id, "cell_id": cell_id, "tier": cell["tier"],
              "bw_profile": cell["bw_profile"], "bw_target_mbps": bw_mbps,
              "device": cell["client_device"], "wall_start": now_iso_utc()}

    await cs.begin_run(run_id, cell_id)

    if cell["tier"] == "static_opt":
        sol = static_opt_placement(Path(args.params), bw_mbps)
        epoch_box[0] += 1
        payload = {"epoch": epoch_box[0], "patch": sol["patch"],
                   "reason": "EV_MANUAL", "origin_ts_ms": time.monotonic() * 1000.0}
        resp = await cs.send("SET_PLACEMENT", payload)
        record["placement"] = {b: v["side"] for b, v in sol["patch"].items()}
        record["params_version"] = sol["params_version"]
        print(f"[matrix] {cell_id}: SET_PLACEMENT epoch={epoch_box[0]} "
              f"placement={record['placement']} resp={bool(resp)}")
    elif cell["tier"] in TIERS:
        await cs.send("FORCE_TIER", {"tier": TIERS[cell["tier"]],
                                     "ttl_s": cell["duration_s"] + 30})
        print(f"[matrix] {cell_id}: FORCE_TIER {TIERS[cell['tier']]}")
    else:
        raise SystemExit(f"ERROR: 未知 tier {cell['tier']!r}（plan 第 {cell['_line']} 行）")

    if cell["bw_profile"] != "net_open":
        prof = load_net_profile(cell["bw_profile"], args.bw_dir)
        await cs.send("INJECT_WEAK_NET",
                      weaknet_payload(prof, ttl_s=cell["duration_s"] + 20))
        print(f"[matrix] {cell_id}: INJECT_WEAK_NET {cell['bw_profile']} "
              f"({prof.get('rate_mbps')}Mbps/{prof.get('latency_ms')}ms)")

    print(f"[matrix] {cell_id}: 采集 {cell['duration_s']:.0f}s ...")
    await asyncio.sleep(cell["duration_s"])

    await cs.send("INJECT_WEAK_NET", clear_payload())  # 显式清除（rate 0 → shaper.clear）
    record["applied_ms"] = cs.applied_ms[:]
    (cell_dir / "notes.json").write_text(
        json.dumps({"commands": cs.log, "record": record}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (cell_dir / "config_snapshot.toml").write_text(
        "\n".join(f"{k} = {json.dumps(v, ensure_ascii=False)}"
                  for k, v in record.items() if k != "applied_ms") + "\n",
        encoding="utf-8")
    await cs.end_run(run_id)
    print(f"[matrix] {cell_id}: END_RUN")
    return record


async def amain(args: argparse.Namespace) -> int:
    plan = read_plan(Path(args.plan), args.only)
    if args.dry_run or os.environ.get("MOCKINTERV_DRY_RUN") == "1":
        print(f"== DRY_RUN：{len(plan)} cell 执行计划（plan={args.plan}）==")
        for cell in plan:
            bw = "不限" if cell["bw_profile"] == "net_open" else cell["bw_profile"]
            line = (f"  {cell['cell_id']:<16} tier={cell['tier']:<10} bw={bw:<9} "
                    f"dev={cell['client_device']:<6} {cell['duration_s']:.0f}s "
                    f"×{cell['repeats']}")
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
    async with ControlSession(args.server) as cs:
        for cell in plan:
            for rep in range(1, cell["repeats"] + 1):
                records.append(await run_cell(cs, cell, rep, session_dir, args, epoch_box))
                if args.between_cells > 0:
                    print(f"[matrix] 回稳等待 {args.between_cells}s ...")
                    await asyncio.sleep(args.between_cells)
    idx_path = session_dir / "cells_index.csv"
    with idx_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "cell_id", "tier", "bw_profile",
                                          "bw_target_mbps", "device", "wall_start"])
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
