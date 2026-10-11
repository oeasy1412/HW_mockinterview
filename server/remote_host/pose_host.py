"""PoseHost —— server 姿态支路：独立推理线程 + freshest-wins 队列 + EMA 平滑 + 0x12 回流。

队列深度 2：put 满则丢最旧（被丢计入 DROP 统计）；0x13(to=server) 播种 EMA 状态。
server 下行前过自身 EMA（与 client 对称，alpha 由 SYNC meta 带来，默认 0.35）。
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

import numpy as np

from common.codec.jpeg import decode_jpeg
from common.codec.keypoints import pack_keypoints
from common.schema.messages import MsgType, Envelope
from common.util.clock import MonoClock
from common.util.logging import get_logger

log = get_logger("dataplane.pose_host")

_DEFAULT_ALPHA = 0.35
_KEYPOINT_COUNT = 33


class PoseHost:
    def __init__(self, pools: Any, send: Any, clock: MonoClock | None = None) -> None:
        self.pools = pools
        self._send = send
        self.clock = clock or MonoClock()
        self.tier = "c2"
        self._engine = pools.pose.get(self.tier) or next(iter(pools.pose.values()))
        self.tier = self._engine.tier if getattr(self._engine, "tier", "stub") != "stub" else self.tier
        # EMA 状态（server 端对称平滑）
        self._ema: np.ndarray | None = None
        self._alpha = _DEFAULT_ALPHA
        self._q: "queue.Queue[tuple[bytes, int, float, float]]" = queue.Queue(maxsize=2)
        self._stop_ev = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pose-host", daemon=True)
        self._thread.start()
        self.stats = {"inferred": 0, "no_det": 0, "dropped_full": 0, "stale": 0}

    # ------------------------------------------------------------------ 上行入口（gateway 线程调用）

    def handle_frame(self, env: Envelope, rx_mono_ms: float) -> None:
        try:
            self._q.put_nowait((env.payload, env.ref, env.ts_ms, rx_mono_ms))
        except queue.Full:
            try:
                self._q.get_nowait()  # freshest-wins：丢最旧
                self.stats["dropped_full"] += 1
            except queue.Empty:
                pass
            try:
                self._q.put_nowait((env.payload, env.ref, env.ts_ms, rx_mono_ms))
            except queue.Full:  # pragma: no cover
                pass

    def handle_kpts_up(self, env: Envelope, rx_mono_ms: float) -> None:
        """本地档关键点上行：server 不推理，仅对账计数（遥测面消费）。"""

    def handle_sync(self, env: Envelope) -> None:
        """0x13 to=server：播种 EMA 状态（payload=528B '<f4'）。"""
        if env.meta.get("to") != "server":
            return
        raw = env.payload
        if len(raw) != _KEYPOINT_COUNT * 4 * 4:
            log.warning("pose sync payload %dB != 528B; ignored", len(raw))
            return
        self._ema = np.frombuffer(raw, dtype="<f4").reshape(_KEYPOINT_COUNT, 4).astype(np.float32)
        self._alpha = float(env.meta.get("alpha", _DEFAULT_ALPHA))

    # ------------------------------------------------------------------ 推理线程

    def _run(self) -> None:
        while not self._stop_ev.is_set():
            try:
                jpeg, ref, ts_ms, rx_ms = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            try:
                bgr = decode_jpeg(jpeg)
            except Exception:  # noqa: BLE001 - 坏帧跳过
                self.stats["stale"] += 1
                continue
            try:
                pts, infer_ms = self._engine.estimate_bgr(bgr, ts_ms=self.clock.now_ms(), frame_seq=ref)
            except TypeError:
                # stub 适配器之外的引擎签名兼容层
                pts, infer_ms = self._engine.estimate_bgr(bgr)
            except Exception:  # noqa: BLE001
                log.exception("pose inference failed")
                continue
            infer_ms = (time.perf_counter() - t0) * 1000 if infer_ms in (None, 0) else float(infer_ms)
            queue_ms = max(0.0, rx_ms - ts_ms)
            det = pts is not None
            if det:
                self._ema = pts if self._ema is None else \
                    self._alpha * pts + (1 - self._alpha) * self._ema
                out = self._ema.astype(np.float32, copy=True)
                np.clip(out, 0.0, 1.0, out=out)
                payload = pack_keypoints(self.clock.now_ms(), ref, out)
                self.stats["inferred"] += 1
            else:
                out = np.zeros((_KEYPOINT_COUNT, 4), dtype=np.float32)
                payload = pack_keypoints(self.clock.now_ms(), ref, out)
                self.stats["no_det"] += 1
            self._send(MsgType.POSE_KPTS_DOWN, ref,
                       {"src": "remote", "tier": self.tier, "infer_ms": round(infer_ms, 3),
                        "queue_ms": round(queue_ms, 3), "det": bool(det)},
                       payload)

    # ------------------------------------------------------------------ 热切换（ServerApplier）

    def apply(self, assignment: Any) -> float:
        """tier 换实例（池预热秒换）。返回耗时 ms。"""
        t0 = time.perf_counter()
        tier = assignment.tier
        if tier == self.tier and self._engine is self.pools.pose.get(tier, self._engine):
            return (time.perf_counter() - t0) * 1000
        eng = self.pools.pose.get(tier)
        if eng is None:
            eng = self.pools._make_pose(tier)
            self.pools.pose[tier] = eng
        old = self._engine
        self._engine = eng
        self.tier = tier
        # 引擎单线程使用：worker 线程内替换指针即完成；旧实例保留在池里可回切
        return (time.perf_counter() - t0) * 1000

    @property
    def assignment_key(self) -> tuple[str, str]:
        return ("server", self.tier)

    def stop(self) -> None:
        self._stop_ev.set()
        self._thread.join(timeout=1.0)
