"""JsonlWriter — experiments/results/<run_id>/telemetry.jsonl 落盘与轮转。
单行=TelemetryEvent JSON；"$" 前缀行为 sink 私有信封（报告工具跳过即纯遥测流）；1s 批量 flush + atexit 兜底。
"""

from __future__ import annotations

import atexit
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.schema.telemetry import TelemetryEvent

FLUSH_INTERVAL_S = 1.0


def resolve_run_id(env_run_id: str | None, explicit: str | None) -> str:
    """优先级 explicit(BEGIN_RUN) > env(MOCKINTERV_RUN_ID) > 自动 UTC 时间戳。"""
    if explicit:
        return explicit
    if env_run_id:
        return env_run_id
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_local")


def format_decision_snapshot(v: dict[str, Any]) -> str:
    """决策快照 → 单行中文摘要（后台日志与控制台共用口径）；None 字段显示"—"。"""
    fps = v.get("fps")
    bw = v.get("bw_mbps")
    rtt = v.get("rtt_ms")
    bl = v.get("backlog_bytes")
    fps_s = f"{fps:.1f}" if fps is not None else "—"
    bw_s = f"{bw:.2f}Mbps" if bw is not None else "—"
    rtt_s = f"{rtt:.0f}ms" if rtt is not None else "—"
    bl_s = f"{round(bl / 1024)}KB" if bl is not None else "—"
    return (f"决策快照: fps={fps_s} bw={bw_s} rtt={rtt_s} 积压={bl_s}"
            f" → {v.get('tier') or '?'} ({v.get('reason') or '—'})")


class JsonlWriter:
    def __init__(self, results_dir: str | Path, env_run_id: str | None = None) -> None:
        self._results_dir = Path(results_dir)
        self._env_run_id = env_run_id or os.environ.get("MOCKINTERV_RUN_ID")
        self._run_id: str | None = None
        self._fh: Any = None
        self._dirty = False
        self._last_flush = 0.0
        atexit.register(self.close)

    @property
    def run_id(self) -> str | None:
        return self._run_id

    @property
    def path(self) -> Path | None:
        return self._results_dir / self._run_id / "telemetry.jsonl" if self._run_id else None

    def begin_run(self, run_id: str | None = None) -> str:
        """轮转：关旧句柄、开 results/<run_id>/telemetry.jsonl。"""
        self._close_fh()
        self._run_id = resolve_run_id(self._env_run_id, run_id)
        d = self._results_dir / self._run_id
        d.mkdir(parents=True, exist_ok=True)
        self._fh = (d / "telemetry.jsonl").open("a", encoding="utf-8")
        self._append_envelope("$run.marker", {"event": "begin", "run_id": self._run_id})
        return self._run_id

    def end_run(self, run_id: str | None = None, meta: dict | None = None) -> str | None:
        """summary_final 行 + meta.json，随后关闭句柄等待下一个 BEGIN。"""
        rid = run_id or self._run_id
        if rid is None:
            return None
        if self._fh is None or self._run_id != rid:
            self.begin_run(rid)
        self._append_envelope("$summary_final", {"run_id": rid, **(meta or {})})
        self.flush()
        d = self._results_dir / rid
        meta_out = {"run_id": rid, **(meta or {})}
        (d / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
        self._append_envelope("$run.marker", {"event": "end", "run_id": rid})
        self.flush()
        self._close_fh()
        self._run_id = None
        return rid

    def append(self, ev: TelemetryEvent) -> None:
        if self._fh is None:
            self.begin_run()
        self._fh.write(ev.model_dump_json() + "\n")
        self._dirty = True
        self.flush_if_due()

    def append_envelope(self, kind: str, value: dict) -> None:
        """sink 私有标记行（$run.marker / $summary_final / $meta）。"""
        if self._fh is None:
            self.begin_run()
        self._append_envelope(kind, value)

    def _append_envelope(self, kind: str, value: dict) -> None:
        assert self._fh is not None
        self._fh.write(json.dumps({"kind": kind, "value": value}, ensure_ascii=False) + "\n")
        self._dirty = True

    def flush_if_due(self) -> None:
        import time

        if self._dirty and time.monotonic() - self._last_flush >= FLUSH_INTERVAL_S:
            self.flush()

    def flush(self) -> None:
        import time

        if self._fh is not None and self._dirty:
            self._fh.flush()
            self._dirty = False
        self._last_flush = time.monotonic()

    def _close_fh(self) -> None:
        if self._fh is not None:
            self.flush()
            self._fh.close()
            self._fh = None

    def close(self) -> None:
        self._close_fh()
