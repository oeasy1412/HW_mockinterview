"""server 进程入口：python -m server --config configs/server.toml。
组合根：:9000 Gateway + :9300 ControlWS + :9301 TelemetryHub + :8300 console_api 全装配。
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

from common.schema.messages import MsgType, unpack_envelope
from common.schema.placement import PlacementConfig
from common.telemetry import make_event
from common.util.logging import get_logger


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="server")
    ap.add_argument("--config", default="configs/server.toml")
    args = ap.parse_args()
    try:
        asyncio.run(_amain(args.config))
    except KeyboardInterrupt:
        pass


async def _amain(config_path: str) -> None:
    from server.console_api import start_console_http, stop_console_http
    from server.controlplane import BWProber, ControlWS
    from server.gateway import Gateway, load_server_config
    from server.telemetry_sink import (JsonlWriter, SummaryAggregator, TelemetryHub,
                                       format_decision_snapshot, telemetry_handler)

    log = get_logger("server")
    cfg = load_server_config(config_path)

    hub = TelemetryHub()
    prober = BWProber(alpha=cfg.probe_alpha)
    ctrl = ControlWS()
    ctrl.attach_hub(hub)
    ctrl.attach_probe(prober)

    writer = JsonlWriter(cfg.sink_results_dir, env_run_id=os.environ.get("MOCKINTERV_RUN_ID"))
    summary = SummaryAggregator(cfg.sink_results_dir, dropped_provider=lambda: hub.dropped)

    def sink_rotate(action: str, run_id: str, meta: dict | None) -> None:
        if action == "BEGIN_RUN":
            writer.begin_run(run_id)
        elif action == "END_RUN":
            writer.end_run(run_id, meta)

    ctrl.attach_sink_rotate(sink_rotate)

    gw = Gateway(cfg)

    # ---- 数据面会话装配：探测帧 + server 侧下行遥测 tap（R 侧信号经遥测面回灌）----
    def on_session_open(session) -> None:
        prober.register(session)

        def tap(mtype: int, buf: bytes) -> None:
            try:
                if mtype in (MsgType.PROBE_UP, MsgType.PROBE_ECHO):
                    pass  # 探测帧/回声帧已由 BWProber handler 消费，不计媒体字节
                else:
                    prober.note_media_bytes(len(buf), time.monotonic() * 1000.0)
                    if mtype == MsgType.POSE_KPTS_DOWN:
                        env = unpack_envelope(buf)
                        hub.inject(make_event(
                            "server", "pose.infer_ms",
                            {"infer_ms": float(env.meta.get("infer_ms", 0.0))},
                            clock=gw.dataplane.clock))
                    elif mtype == MsgType.ASR_PARTIAL_DOWN:
                        env = unpack_envelope(buf)
                        infer_ms = float(env.meta.get("infer_ms", 0.0))
                        if infer_ms > 0:
                            # 0x20 块恒 100ms PCM → rtf_last = 解码耗时/块时长
                            hub.inject(make_event(
                                "server", "asr.rtf",
                                {"rtf_last": round(infer_ms / 100.0, 4)},
                                branch="asr", clock=gw.dataplane.clock))
                    elif mtype == MsgType.SCORE_RESULT_DOWN:
                        env = unpack_envelope(buf)
                        hub.inject(make_event(
                            "server", "score.infer_ms",
                            {"infer_ms": float(env.meta.get("infer_ms", 0.0))},
                            branch="score", clock=gw.dataplane.clock))
            except Exception:  # noqa: BLE001 - 观测面故障绝不阻塞数据面
                pass

        session.set_downstream_tap(tap)

    gw.dataplane.on_session_open = on_session_open

    # ---- placement 公告 → server BranchRouter（ServerApplier）----
    async def on_placement(payload: dict) -> None:
        try:
            pcfg = PlacementConfig.model_validate(payload)
            # 冷建引擎可长达数秒（laya 约 9s），必须卸到线程，否则阻塞事件循环
            out = await asyncio.to_thread(gw.applier.apply, pcfg)
            log.info("server applier epoch=%s -> %s", pcfg.epoch, out)
        except Exception:  # noqa: BLE001 - 换档失败必留痕，不再静默吞
            log.exception("server on_placement failed (epoch=%s)",
                          payload.get("epoch") if isinstance(payload, dict) else None)

    ctrl.attach_placement_sink(on_placement)

    # ---- 端口挂载 ----
    gw.serve_control(ctrl.handler)
    gw.serve_telemetry(telemetry_handler(hub))

    console_port = 8300  # :8300 唯一属主 = console_api（不再读配置）；本机 Windows 保留段 7933-8032 含 :8000，控制台固定 :8300

    def healthz() -> dict:
        snap = ctrl.build_snapshot()
        return {"status": "ok", "sessions": len(gw.dataplane.sessions),
                "client_connected": ctrl.client_connected, "epoch": snap["epoch"],
                "tier": snap["tier"], "state": snap["state"]}

    console = start_console_http(ctrl.build_snapshot, healthz_fn=healthz,
                                 port=console_port)
    log.info("console+healthz :%d ready", console_port)

    # ---- hub 落盘泵：telemetry.jsonl + summary.csv ----
    run_id = writer.begin_run(None)
    log.info("telemetry sink: %s", writer.path)

    async def sink_pump() -> None:
        q = hub.subscribe()
        while True:
            ev = await q.get()
            try:
                writer.append(ev)
                summary.on_event(ev)
                if ev.kind == "fault.decision_snapshot":  # 决策快照（5s 一条）：后台留痕
                    log.info(format_decision_snapshot(ev.value))
            except Exception:  # noqa: BLE001 - append 抛错不再静默杀落盘泵
                log.exception("telemetry sink append failed")

    tasks = [asyncio.create_task(ctrl.ping_loop(), name="ctrl-ping"),
             asyncio.create_task(ctrl.snapshot_loop(), name="ctrl-snapshot"),
             asyncio.create_task(sink_pump(), name="sink-pump")]

    log.info("models warm: pose=%s asr=%s score=%s",
             {k: round(v) for k, v in gw.pools.pose_warm_ms.items()},
             {k: round(v) for k, v in gw.pools.asr_warm_ms.items()},
             sorted(gw.pools.score))
    try:
        await gw.run_async()
    finally:
        for t in tasks:
            t.cancel()
        summary.close()
        writer.close()
        stop_console_http(console)
        log.info("server stopped (run_id=%s)", run_id)


if __name__ == "__main__":
    main()
