"""client 进程入口（决策宿主全装配）：python -m client --config configs/client_loopback.toml"""

from __future__ import annotations

import argparse
import asyncio
import sys


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="client")
    ap.add_argument("--config", default="configs/client_loopback.toml")
    args = ap.parse_args()

    from client.app import ClientApp, load_client_config

    app = ClientApp(load_client_config(args.config))
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
