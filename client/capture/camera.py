"""摄像头采集线程：CAP_DSHOW + 最新帧槽 + 预设热切换；device="null" 为 person.jpg 循环器。

DP-3（plan-drafts/02-dataplane.md §5.1/§8）：无摄像头机器走 --null 主验收路径。
帧产出口径 = common/backends/types.Frame（JPEG 载荷，frame_seq 全程连续单调）。
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from common.backends.types import Frame
from common.codec.jpeg import encode_jpeg
from common.util.clock import MonoClock
from common.util.config import resolve_repo_path
from common.util.logging import get_logger

log = get_logger("capture.camera")

DEFAULT_LOOP_IMAGE = "models/pose/person.jpg"
REOPEN_SECS = 1.0  # 摄像头拔出/打开失败后的重开间隔


class CameraWorker(threading.Thread):
    """采集线程（daemon=True，调用方 start()）。

    cfg 键：
      device       int | "null"，默认 "null"（person.jpg 循环器）
      width/height/fps  预设 (640,480,30) / (320,240,15)
      jpeg_quality 70
      loop_image   null 模式循环图，默认 models/pose/person.jpg

    最新帧槽语义：采集线程只覆写槽不积压，read_latest() 丢帧读。
    异常不中断线程：log + error 计数，设备侧失败每 1s 自动重开（frame_seq 不断档）。
    """

    def __init__(self, cfg: dict | None = None, clock: MonoClock | None = None) -> None:
        super().__init__(name="camera-worker", daemon=True)
        cfg = cfg or {}
        device = cfg.get("device", "null")
        self._device: int | str = "null" if device == "null" else int(device)
        self._quality = int(cfg.get("jpeg_quality", 70))
        self._loop_image_path = resolve_repo_path(cfg.get("loop_image") or DEFAULT_LOOP_IMAGE)
        self._clock = clock or MonoClock()
        self._lock = threading.Lock()
        self._halt = threading.Event()
        # 采集参数（apply_preset 锁内热切换，下一帧生效）
        self._width = int(cfg.get("width", 640))
        self._height = int(cfg.get("height", 480))
        self._fps = int(cfg.get("fps", 30))
        self._applied: tuple[int, int, int] | None = None  # 设备侧已 set 的 (w,h,fps)
        # 状态
        self._last: Frame | None = None
        self._frame_seq = 0
        self._frames = 0
        self._errors = 0
        self._loop_bgr: np.ndarray | None = None  # null 模式底图（按分辨率缓存）
        self._loop_key: tuple[int, int] | None = None
        self._fps_ema: float | None = None  # 实测帧率（D10 ③：monitor 观测）
        self._prev_ts_ms: float | None = None

    # ------------------------------------------------------------------ 公开接口

    def read_latest(self) -> Frame | None:
        """最新帧（不弹出：同帧可重复读，采集侧丢旧留新）。"""
        with self._lock:
            return self._last

    def apply_preset(self, width: int, height: int, fps: int) -> None:
        """热切换预设（锁内换参数，下一帧生效；C3 档位联动）。"""
        with self._lock:
            self._width = int(width)
            self._height = int(height)
            self._fps = int(fps)

    def stop(self, timeout: float = 5.0) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout)

    @property
    def frames_produced(self) -> int:
        return self._frames

    @property
    def error_count(self) -> int:
        return self._errors

    @property
    def actual_fps(self) -> float | None:
        """实测帧率（EMA α=0.2，帧间间隔推算）。首帧前为 None。"""
        return self._fps_ema

    # ------------------------------------------------------------------ 线程主循环

    def run(self) -> None:
        cap: cv2.VideoCapture | None = None
        next_t = self._clock.now_ms()
        while not self._halt.is_set():
            w, h, fps = self._snapshot()
            if cap is None and self._device != "null":
                cap = self._open_device(w, h, fps)
                if cap is None:
                    if self._halt.wait(REOPEN_SECS):
                        break
                    continue
            try:
                bgr = self._grab(cap, w, h, fps)
                jpeg = encode_jpeg(bgr, quality=self._quality)
            except Exception as exc:  # 拔出/驱动抖动：log+计数，1s 后重开，线程不退出
                self._errors += 1
                log.warning("capture error #%d: %s", self._errors, exc)
                if cap is not None:
                    cap.release()
                    cap = None
                    self._applied = None
                if self._halt.wait(REOPEN_SECS):
                    break
                continue
            ts_ms = self._clock.now_ms()
            frame = Frame(
                ts_ms=ts_ms,
                frame_seq=self._frame_seq + 1,  # 全程连续单调（1 起，0 保留）
                jpeg=jpeg,
                width=w,
                height=h,
            )
            with self._lock:
                self._frame_seq = frame.frame_seq
                self._last = frame
                self._frames += 1
                if self._prev_ts_ms is not None:
                    inst = 1000.0 / max(ts_ms - self._prev_ts_ms, 1e-6)
                    self._fps_ema = inst if self._fps_ema is None else 0.2 * inst + 0.8 * self._fps_ema
                self._prev_ts_ms = ts_ms
            # sleep 节流至 target_fps：deadline 恒速推进=实测耗时补偿；落后超一周期即重同步
            next_t += 1000.0 / fps
            now = self._clock.now_ms()
            if next_t <= now:
                next_t = now
            self._sleep_until(next_t)
        if cap is not None:
            cap.release()

    # ------------------------------------------------------------------ 内部

    def _snapshot(self) -> tuple[int, int, int]:
        with self._lock:
            return self._width, self._height, self._fps

    def _open_device(self, w: int, h: int, fps: int) -> cv2.VideoCapture | None:
        try:
            cap = cv2.VideoCapture(self._device, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"cannot open device {self._device} via CAP_DSHOW")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._applied = (w, h, fps)
            return cap
        except Exception as exc:
            self._errors += 1
            log.warning("open device %s failed: %s", self._device, exc)
            return None

    def _grab(self, cap: cv2.VideoCapture | None, w: int, h: int, fps: int) -> np.ndarray:
        if self._device == "null":
            return self._null_frame(w, h)
        assert cap is not None
        self._ensure_format(cap, w, h, fps)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError("cap.read() returned no frame")
        if bgr.shape[1] != w or bgr.shape[0] != h:  # 设备不支持目标尺寸 → 软 resize 兜底
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        return bgr

    def _ensure_format(self, cap: cv2.VideoCapture, w: int, h: int, fps: int) -> None:
        """apply_preset 热切换落地：设备侧 set + BUFFERSIZE 重申；实际分辨率不符走软 resize。"""
        if self._applied == (w, h, fps):
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != (w, h):
            log.info("device gives %dx%d, soft-resize to %dx%d", got[0], got[1], w, h)
        self._applied = (w, h, fps)

    def _null_frame(self, w: int, h: int) -> np.ndarray:
        img = self._loop_bgr
        if img is None or self._loop_key != (w, h):
            img = cv2.imread(str(self._loop_image_path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"loop image unreadable: {self._loop_image_path}")
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            self._loop_bgr = img
            self._loop_key = (w, h)
        # 每帧轻微亮度扰动（±3 循环）：JPEG 字节不完全相同，便于下游去重观测；编码开销真实保留
        delta = self._frames % 7 - 3
        if delta:
            img = cv2.convertScaleAbs(img, alpha=1.0, beta=float(delta))
        return img

    def _sleep_until(self, deadline_ms: float) -> None:
        """time.sleep 分片节流。Windows 上 Event.wait 粒度 15ms（实测 drift 15%），禁用。"""
        while not self._halt.is_set():
            remaining = (deadline_ms - self._clock.now_ms()) / 1000.0
            if remaining <= 0.0:
                return
            time.sleep(min(remaining, 0.05))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="camera capture smoke（DP-3）")
    ap.add_argument("--null", action="store_true", help="无摄像头：person.jpg 循环器")
    ap.add_argument("--device", type=int, default=None, help="真实摄像头索引（CAP_DSHOW）")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--secs", type=float, default=3.0)
    args = ap.parse_args(argv)

    device: int | str = "null" if args.null else (args.device if args.device is not None else "null")
    cam = CameraWorker(
        {"device": device, "width": args.width, "height": args.height, "fps": args.fps}
    )
    cam.start()
    time.sleep(args.secs)
    cam.stop()

    expect = args.secs * args.fps
    drift = abs(cam.frames_produced - expect) / expect * 100.0 if expect else 0.0
    print(f"frames={cam.frames_produced} drift={drift:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
