"""ServerApplier —— server 侧 placement 执行半区（DP-4 §6.6）。

apply(cfg) → 逐支路 diff（side==server 才归 server 管）→ host.apply；
返回 per-branch 耗时 ms（None=无变化 skipped / 非本端），供 03 组 ACK 的 server 半段。
数据面 host 不主动发 0x13（EMA 迁移由 client 发起，server 只被动播种）。
"""

from __future__ import annotations

import time
from typing import Any, Callable

from common.schema.placement import PlacementConfig
from common.util.logging import get_logger

log = get_logger("dataplane.applier")

HostsFn = Callable[[], tuple[Any, Any, Any] | None]  # () -> (pose, asr, score) | None


class ServerApplier:
    def __init__(self, get_hosts: HostsFn) -> None:
        self._get_hosts = get_hosts

    def apply(self, cfg: PlacementConfig) -> dict[str, float | None]:
        hosts = self._get_hosts()
        out: dict[str, float | None] = {"pose": None, "asr": None, "score": None}
        if hosts is None:
            return out
        pose, asr, score = hosts
        for branch, host in (("pose", pose), ("asr", asr), ("score", score)):
            asg = cfg.assignments[branch]
            if asg.side != "server":
                continue  # client 支路不归 server 执行半区
            if host.assignment_key == ("server", asg.tier):
                continue  # skipped：无变化
            t0 = time.perf_counter()
            host.apply(asg)
            out[branch] = round((time.perf_counter() - t0) * 1000, 3)
            log.info("applied %s -> %s in %.1fms", branch, asg.tier, out[branch])
        return out
