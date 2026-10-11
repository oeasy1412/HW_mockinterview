"""E4.2 inject.py —— 弱网注入直连工具（跑批/调试；04 计划 §6）。

组装 INJECT_WEAK_NET 命令经 server:9300 下发后退出；ttl 到期自动清除（执行器定时器）。
--clear 发 rate_mbps=0（执行器：<=0 → WeakNetShaper.clear()）。
只作用于数据面 :9000（铁律）；控制面 ping 看不到注入延迟，
EV_RTT_UP 取 max(控制面 ping, 数据面探测回声)（03 定稿口径）。

用法：
  ...\\python.exe experiments\\matrix\\inject.py --control ws://192.168.50.1:9300 ^
      --rate-mbps 1 --rtt-ms 40 --jitter-ms 15 --ttl 30
  ...\\python.exe experiments\\matrix\\inject.py --control ws://192.168.50.1:9300 --clear
  ...\\python.exe experiments\\matrix\\inject.py --profile net_1m --control ws://... --ttl 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.matrix.ctrl import (  # noqa: E402
    ControlSession, clear_payload, load_net_profile, weaknet_payload,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="INJECT_WEAK_NET 直连下发工具（只限 :9000）")
    ap.add_argument("--control", default=os.environ.get("MOCKINTERV_CONTROL",
                                                        "ws://192.168.50.1:9300"))
    ap.add_argument("--profile", help="configs/profiles/<name>.toml 预设（与标量参数二选一）")
    ap.add_argument("--rate-mbps", type=float, help="上行限速；0 与 --clear 等价")
    ap.add_argument("--rtt-ms", type=float, default=0.0, help="单程延迟注入（上下行都加）")
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--loss-pct", type=float, default=0.0)
    ap.add_argument("--ttl", type=float, default=20.0, help="秒；到期自动清除（安全网）")
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印将下发的 JSON，不连接")
    return ap.parse_args()


async def run(args: argparse.Namespace) -> int:
    if args.clear:
        payload = clear_payload()
    elif args.profile:
        payload = weaknet_payload(load_net_profile(args.profile), ttl_s=args.ttl)
    elif args.rate_mbps is not None:
        payload = weaknet_payload(
            {"rate_mbps": args.rate_mbps, "latency_ms": args.rtt_ms,
             "jitter_ms": args.jitter_ms, "loss_pct": args.loss_pct}, ttl_s=args.ttl)
    else:
        print("需指定 --profile 或 --rate-mbps（或 --clear）", file=sys.stderr)
        return 2

    wire = json.dumps({"cmd": "INJECT_WEAK_NET", "req_id": "inject-cli",
                       "payload": payload}, ensure_ascii=False)
    if args.dry_run or os.environ.get("MOCKINTERV_DRY_RUN") == "1":
        print(f"[inject] DRY_RUN → {args.control}\n{wire}")
        return 0
    async with ControlSession(args.control) as cs:
        resp = await cs.send("INJECT_WEAK_NET", payload)
        print(f"[inject] 下发完成 → {args.control} resp={json.dumps(resp, ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
