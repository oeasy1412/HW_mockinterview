"""E4.3 calibrate_net.py —— 限速校准用例（风险台账 R4：实验前 30s 校准，04 计划 §6）。

逐档：下发 INJECT_WEAK_NET → 等 3s 稳态 → 采 --duration 秒的 net.bw_probe 吞吐与
net.data_rtt_ms → 断言 measured ∈ [ratio_lo, ratio_hi]×rate 且
data_rtt_p50 ∈ latency ± 3×jitter → 清除 → 输出表格。任一 fail → 退出码 5（阻断跑批）。

手动段（iperf3 裸链路基线，流量不经应用层 shaper，只验裸链路）：
  server:  iperf3 -s                       client:  iperf3 -c 192.168.50.1 -t 10 -R
  client:  ping 192.168.50.1 -n 20         → host.net_up_mbps.baseline / 裸 RTT 记入 notes.md

--dry-run：模拟测量值走完断言与表格输出（MOCKINTERV_DRY_RUN=1 等价），零网络。
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.matrix.ctrl import (  # noqa: E402
    ControlSession, clear_payload, load_net_profile, weaknet_payload,
)

RATE_TO_PRESET = {20: "net_20m", 5: "net_5m", 1: "net_1m"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="限速三档校准（实验前 30s，fail → 退出码 5）")
    ap.add_argument("--control", default=os.environ.get("MOCKINTERV_CONTROL",
                                                        "ws://192.168.50.1:9300"))
    ap.add_argument("--rates", type=float, nargs="+", default=[20, 5, 1])
    ap.add_argument("--duration", type=float, default=10.0, help="每档采样窗 s")
    ap.add_argument("--ratio-lo", type=float, default=0.8)
    ap.add_argument("--ratio-hi", type=float, default=1.0)
    ap.add_argument("--settle", type=float, default=3.0, help="注入后稳态等待 s")
    ap.add_argument("--bw-dir", default="configs/profiles")
    ap.add_argument("--out", default=None, help="校准 CSV 落点（缺省 stdout）")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


async def collect_telemetry(tel_uri: str, seconds: float) -> dict[str, list[float]]:
    """订阅 :9301 遥测，采 net.bw_probe / net.data_rtt_ms。"""
    import websockets
    got: dict[str, list[float]] = {"bw": [], "rtt": []}
    deadline = time.monotonic() + seconds
    try:
        async with websockets.connect(tel_uri, open_timeout=3, close_timeout=1) as ws:
            while time.monotonic() < deadline:
                remain = deadline - time.monotonic()
                try:
                    raw = await asyncio.wait_for(ws.recv(), remain)
                except asyncio.TimeoutError:
                    break
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = ev.get("kind", "")
                value = ev.get("value")
                if kind == "net.bw_probe" and isinstance(value, (int, float)):
                    got["bw"].append(float(value))
                elif kind in ("net.data_rtt_ms", "fault.net_data_rtt_ms") \
                        and isinstance(value, (int, float)):
                    got["rtt"].append(float(value))
    except Exception as e:
        print(f"[calibrate] WARN: 遥测订阅失败（{type(e).__name__}: {e}）", file=sys.stderr)
    return got


async def amain(args: argparse.Namespace) -> int:
    rows = []
    exit_code = 0
    if args.dry_run or os.environ.get("MOCKINTERV_DRY_RUN") == "1":
        print("== DRY_RUN：模拟测量值（全部按 ratio 0.94 / rtt+1ms 生成）==")
        for rate in args.rates:
            prof = load_net_profile(RATE_TO_PRESET.get(int(rate), f"net_{int(rate)}m"),
                                    args.bw_dir) if int(rate) in RATE_TO_PRESET else \
                {"rate_mbps": rate, "latency_ms": 0, "jitter_ms": 0}
            latency, jitter = float(prof.get("latency_ms", 0)), float(prof.get("jitter_ms", 0))
            measured, rtt_p50 = rate * 0.94, latency + 1.0
            ok = (args.ratio_lo <= measured / rate <= args.ratio_hi
                  and abs(rtt_p50 - latency) <= 3 * max(jitter, 1e-9))
            rows.append({"rate_mbps": rate, "measured_mbps": measured,
                         "ratio": round(measured / rate, 2), "data_rtt_p50_ms": rtt_p50,
                         "expect_rtt_ms": latency, "pass": "✓" if ok else "✗"})
            exit_code |= 0 if ok else 5
    else:
        tel_uri = args.control.replace(":9300", ":9301")
        async with ControlSession(args.control) as cs:
            for rate in args.rates:
                prof = load_net_profile(RATE_TO_PRESET.get(int(rate), f"net_{int(rate)}m"),
                                        args.bw_dir) if int(rate) in RATE_TO_PRESET else \
                    {"rate_mbps": rate, "latency_ms": 0, "jitter_ms": 0}
                latency, jitter = float(prof.get("latency_ms", 0)), float(prof.get("jitter_ms", 0))
                print(f"[calibrate] 注入 {rate}Mbps（稳态 {args.settle}s + 采样 {args.duration}s）")
                await cs.send("INJECT_WEAK_NET", weaknet_payload(prof, ttl_s=0))
                await asyncio.sleep(args.settle)
                tel = await collect_telemetry(tel_uri, args.duration)
                await cs.send("INJECT_WEAK_NET", clear_payload())
                if not tel["bw"]:
                    print(f"[calibrate] FAIL: rate={rate} 无 net.bw_probe 样本（遥测面不通）")
                    rows.append({"rate_mbps": rate, "measured_mbps": "", "ratio": "",
                                 "data_rtt_p50_ms": "", "expect_rtt_ms": latency, "pass": "✗"})
                    exit_code = 5
                    continue
                measured = statistics.median(tel["bw"])
                rtt_p50 = statistics.median(tel["rtt"]) if tel["rtt"] else float("nan")
                ok = (args.ratio_lo <= measured / rate <= args.ratio_hi
                      and abs(rtt_p50 - latency) <= 3 * max(jitter, 1e-9))
                rows.append({"rate_mbps": rate, "measured_mbps": round(measured, 2),
                             "ratio": round(measured / rate, 2),
                             "data_rtt_p50_ms": round(rtt_p50, 1),
                             "expect_rtt_ms": latency, "pass": "✓" if ok else "✗"})
                if not ok:
                    exit_code = 5

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["rate_mbps", "measured_mbps", "ratio",
                                        "data_rtt_p50_ms", "expect_rtt_ms", "pass"],
                       lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    table = buf.getvalue()
    print(table, end="")
    if args.out:
        Path(args.out).write_text(table, encoding="utf-8")
        print(f"[calibrate] 校准表 → {args.out}")
    if exit_code:
        print(f"[calibrate] FAIL（退出码 5）——校准不过，阻断矩阵跑批。"
              f"排查：裸链路基线 iperf3/ping、shaper 挂载点、遥测订阅", file=sys.stderr)
    return exit_code


def main() -> None:
    raise SystemExit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()
