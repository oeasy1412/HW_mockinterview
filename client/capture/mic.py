"""麦克风采集线程：InputStream 回调入环 + 消费线程组装 100ms AudioChunk；null 模式 = wav 实时重放器（无音频设备主验收路径）。
回调侧绝不阻塞（deque 满丢最旧+starved 计数）；出站队列**无损**（音频不允许丢块，丢块=ASR 缺词），积压 >50 块告警不下丢。"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import wave
from collections import deque
from pathlib import Path

from common.backends.types import AudioChunk
from common.util.clock import MonoClock, sleep_until
from common.util.config import resolve_repo_path
from common.util.logging import get_logger

log = get_logger("capture.mic")

SAMPLE_RATE = 16000
CHUNK_MS = 100.0
CHUNK_BYTES = 3200  # 100ms @16k mono s16le
QUEUE_MAX = 64
BACKLOG_ALARM = 50  # 出站积压告警阈值（无损队列：只告警不丢）

DEFAULT_WAV = "models/asr_paraformer/0.wav"


class MicWorker(threading.Thread):
    """采集线程（daemon=True，调用方 start()）；stats.produced/starved/backlog 各计数单线程写（GIL 原子读），backlog>50 告警。"""

    def __init__(self, cfg: dict | None = None, clock: MonoClock | None = None) -> None:
        super().__init__(name="mic-worker", daemon=True)
        cfg = cfg or {}
        device = cfg.get("device", "null")
        self._is_null = device == "null"
        self._device: int | None = None if self._is_null else int(device)
        self._wav_path = resolve_repo_path(cfg.get("wav") or DEFAULT_WAV)
        # 播放列表：audio_source（wav 路径列表）顺序播放、播完循环；缺省回退单 wav 键
        self._playlist: list[Path] = [
            resolve_repo_path(p) for p in (cfg.get("audio_source") or [])
        ] or [self._wav_path]
        self._loop = bool(cfg.get("loop", False))
        self._clock = clock or MonoClock()
        self._halt = threading.Event()
        self._raw: deque[bytes] = deque(maxlen=QUEUE_MAX)
        self._out: deque[AudioChunk] = deque()  # 无损出站队列（丢块=缺词，禁 drop）
        self._stats = {"produced": 0, "starved": 0}
        self._backlog_warned = False
        self._seq = 0
        self._buf = bytearray()  # 消费线程私有组包缓冲

    # ------------------------------------------------------------------ 公开接口

    def read(self) -> AudioChunk | None:
        """非阻塞取一块。"""
        try:
            return self._out.popleft()
        except IndexError:
            return None

    @property
    def stats(self) -> dict[str, int]:
        d = dict(self._stats)
        d["backlog"] = len(self._out)
        return d

    def stop(self, timeout: float = 5.0) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout)

    # ------------------------------------------------------------------ 线程

    def run(self) -> None:
        consumer = threading.Thread(target=self._consume, name="mic-consumer", daemon=True)
        consumer.start()
        try:
            if self._is_null:
                self._run_null()
            else:
                self._run_device()
        finally:
            self._halt.set()  # 生产者退出（含异常）→ 消费者清空残留后退出
            consumer.join(2.0)

    def _run_null(self) -> None:
        """wav → 100ms 切片，sleep 节流实时重放；播放列表顺序播放、播完循环；
        loop=False 时播完列表即停止产出（线程保持可 stop）。"""
        chunks: list[bytes] = []  # 预切好的整块序列（每文件零头补零成整块）
        log.info("mic playlist: %d 个 wav（顺序播放、播完循环）", len(self._playlist))
        for wav_path in self._playlist:
            pcm = self._read_wav_path(wav_path)
            if len(pcm) % CHUNK_BYTES:
                pcm += b"\x00" * (CHUNK_BYTES - len(pcm) % CHUNK_BYTES)
            chunks.extend(pcm[pos:pos + CHUNK_BYTES] for pos in range(0, len(pcm), CHUNK_BYTES))
        next_t = self._clock.now_ms()
        pos = 0
        while not self._halt.is_set():
            if pos >= len(chunks):
                if not self._loop:
                    self._halt.wait()
                    continue
                pos = 0
            self._push_raw(chunks[pos])
            pos += 1
            next_t += CHUNK_MS  # 实时重放：时间基真实消耗
            now = self._clock.now_ms()
            if next_t <= now:
                next_t = now
            sleep_until(self._halt, self._clock, next_t)

    def _run_device(self) -> None:
        """真机路径：sounddevice.InputStream 16k/mono/int16/blocksize=1600。"""
        try:
            import sounddevice as sd
        except Exception as exc:
            log.error("sounddevice unavailable: %s（本机无音频设备请用 --null）", exc)
            return
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=1600,
                device=self._device,
                callback=self._on_audio,
            ):
                self._halt.wait()
        except Exception as exc:
            log.error("microphone stream failed: %s（无麦克风/被占用请用 --null；device=%s）",
                      exc, self._device)

    def _on_audio(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        """PortAudio 回调线程：tobytes() 后与 null 模式同口径入环，绝不阻塞。"""
        self._push_raw(indata.tobytes())

    def _push_raw(self, block: bytes) -> None:
        """null 模式生产端：与回调同口径入环。"""
        if len(self._raw) == self._raw.maxlen:
            self._raw.popleft()
            self._stats["starved"] += 1
        self._raw.append(block)

    def _consume(self) -> None:
        """独立消费线程：组包 3200B → AudioChunk 出站（deque 操作 GIL 原子，无锁）。"""
        while True:
            if self._raw:
                self._buf += self._raw.popleft()
                while len(self._buf) >= CHUNK_BYTES:
                    payload = bytes(self._buf[:CHUNK_BYTES])
                    del self._buf[:CHUNK_BYTES]
                    self._emit(payload)
                continue
            if self._halt.is_set():
                return  # 残留已清空
            time.sleep(0.005)  # deque 无阻塞原语；轮询抖动 ≤ 数 ms，采集路径可忽略

    def _emit(self, payload: bytes) -> None:
        self._seq += 1  # 单调，1 起（0 保留口径与 frame_seq 一致）
        self._out.append(
            AudioChunk(
                ts_ms=self._clock.now_ms(),
                seq=self._seq,
                payload=payload,
                codec="pcm",
                pcm_ms=CHUNK_MS,
                sample_rate=SAMPLE_RATE,
            )
        )
        self._stats["produced"] += 1
        # 无损队列只加压不丢弃：越过阈值告警一次，回落到一半以下重新武装（防刷屏）
        depth = len(self._out)
        if depth > BACKLOG_ALARM and not self._backlog_warned:
            self._backlog_warned = True
            log.warning("audio out backlog=%d > %d chunks：下游消费太慢（无损，不丢块）",
                        depth, BACKLOG_ALARM)
        elif depth <= BACKLOG_ALARM // 2 and self._backlog_warned:
            self._backlog_warned = False

    def _read_wav(self) -> bytes:
        return self._read_wav_path(self._wav_path)

    def _read_wav_path(self, wav_path: Path) -> bytes:
        with wave.open(str(wav_path), "rb") as w:
            if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise ValueError(
                    f"wav must be 16k mono s16le: {wav_path}"
                    f" (got {w.getframerate()}Hz x{w.getnchannels()} {w.getsampwidth() * 8}bit)"
                )
            return w.readframes(w.getnframes())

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
    ap = argparse.ArgumentParser(description="mic capture smoke：采集数秒并统计音频块")
    ap.add_argument("--null", action="store_true", help="无麦克风：wav 实时重放器")
    ap.add_argument("--device", type=int, default=None, help="真实麦克风索引")
    ap.add_argument("--wav", default=None, help="null 模式重放文件（默认 models/asr_paraformer/0.wav）")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--secs", type=float, default=2.0)
    args = ap.parse_args(argv)

    device: int | str = "null" if args.null else (args.device if args.device is not None else "null")
    cfg: dict = {"device": device}
    if args.wav:
        cfg["wav"] = args.wav
    mic = MicWorker(cfg)
    mic.start()

    deadline = time.perf_counter() + args.secs
    chunks = 0
    while time.perf_counter() < deadline:
        if mic.read() is not None:
            chunks += 1
        else:
            time.sleep(0.005)
    mic.stop()
    while mic.read() is not None:  # 排干在途块
        chunks += 1
    print(f"chunks={chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
