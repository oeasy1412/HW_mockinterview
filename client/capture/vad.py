"""Silero VAD + 句门控 SentenceGate：100ms 块多数表决 → open/close 事件。

状态机（plan-drafts/02-dataplane.md §5.1，DP-3）：
  CLOSED --连续 3 块有声(300ms)--> OPEN（sentence_id++，首个 open sid=1，0 保留）
  OPEN   --连续 5 块静音(500ms tail)--> close 回 CLOSED
  OPEN   --持续 >20s--> 强制收口（用块 ts_ms 判断）
窗口径：512 样本/窗；块 1600 样本 = 3×512 + 64 余量滚动（每 8 块凑出 1 个第 4 窗，
均值 3.125 窗/块 = 实时口径）；块 voiced = 多数窗 prob > thr。
vad=None 时窗判定退化为 RMS 能量阈值（确定性，测试/无 torch 路径）。
"""

from __future__ import annotations

import argparse
import sys
import wave
from dataclasses import dataclass

import numpy as np

from common.backends.types import AudioChunk
from common.util.config import resolve_repo_path

SAMPLE_RATE = 16000
WINDOW = 512
CHUNK_MS = 100.0
CHUNK_BYTES = 3200  # 100ms @16k mono s16le
ENERGY_RMS_THR = 0.01  # vad=None 能量判定阈值（s16le→f32 归一化后 RMS）

OPEN_CHUNKS = 3  # 连续 3 块有声 → open（300ms）
TAIL_CHUNKS = 5  # 连续 5 块静音 → close（500ms tail）
MAX_OPEN_MS = 20_000.0


@dataclass(frozen=True, slots=True)
class VadEvent:
    kind: str  # "open" | "close"
    sentence_id: int
    ts_ms: float


class SileroVAD:
    """silero-vad TorchScript 模型薄封装；512 样本 f32 窗 → 语音概率。"""

    def __init__(self) -> None:
        import torch  # 懒加载：torch import ≈3s，能量路径不付
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()

    def prob(self, f32_samples_512: np.ndarray) -> float:
        x = np.ascontiguousarray(f32_samples_512, dtype=np.float32)
        if x.shape != (WINDOW,):
            raise ValueError(f"SileroVAD expects ({WINDOW},) float32, got {x.shape}")
        with self._torch.no_grad():
            return float(self._model(self._torch.from_numpy(x), SAMPLE_RATE).item())

    def reset(self) -> None:
        """清模型内部 RNN 状态（独立音频流之间）。pip jit 无 reset_state，重载最可靠。"""
        from silero_vad import load_silero_vad

        self._model = load_silero_vad()


class SentenceGate:
    """100ms 块 → VAD 窗多数表决 → 句边界事件。非线程安全（单消费线程调用）。"""

    def __init__(self, vad: SileroVAD | None = None, thr: float = 0.5) -> None:
        self._vad = vad
        self._thr = float(thr)
        self._open = False
        self._voiced_run = 0
        self._silent_run = 0
        self._sid = 0  # 0 保留；首个 open → sid=1
        self._open_ts = 0.0
        self._roll = np.zeros(0, dtype=np.float32)  # 跨块滚动余量（<512 样本）

    @property
    def sentence_id(self) -> int:
        return self._sid

    def feed(self, chunk: AudioChunk) -> VadEvent | None:
        """喂一块（100ms），返回本块触发的 VadEvent（至多一个）。"""
        f32 = np.frombuffer(chunk.payload, dtype="<i2").astype(np.float32) / 32768.0
        self._roll = np.concatenate([self._roll, f32])
        votes = total = 0
        while len(self._roll) >= WINDOW:
            if self._window_prob(self._roll[:WINDOW]) > self._thr:
                votes += 1
            total += 1
            self._roll = self._roll[WINDOW:]
        voiced = total > 0 and votes * 2 > total  # 多数表决
        now = float(chunk.ts_ms)
        if not self._open:
            if voiced:
                self._voiced_run += 1
                if self._voiced_run >= OPEN_CHUNKS:
                    self._open = True
                    self._sid += 1
                    self._open_ts = now
                    self._voiced_run = self._silent_run = 0
                    return VadEvent("open", self._sid, now)
            else:
                self._voiced_run = 0
            return None
        # OPEN：先判 20s 强制收口，再走 500ms tail
        if now - self._open_ts > MAX_OPEN_MS:
            return self._close(now)
        if voiced:
            self._silent_run = 0
            return None
        self._silent_run += 1
        if self._silent_run >= TAIL_CHUNKS:
            return self._close(now)
        return None

    # ------------------------------------------------------------------ 内部

    def _close(self, ts_ms: float) -> VadEvent:
        self._open = False
        self._voiced_run = self._silent_run = 0
        return VadEvent("close", self._sid, ts_ms)

    def _window_prob(self, win: np.ndarray) -> float:
        if self._vad is None:
            return 1.0 if float(np.sqrt(np.mean(win * win))) > ENERGY_RMS_THR else 0.0
        return self._vad.prob(win)


def stream_events(pcm_s16le: bytes, gate: SentenceGate) -> list[VadEvent]:
    """整段 s16le PCM 按 100ms 切块喂 gate；ts_ms = 块序 × 100ms（流内相对时刻）。"""
    events: list[VadEvent] = []
    for i in range(len(pcm_s16le) // CHUNK_BYTES):
        ev = gate.feed(
            AudioChunk(
                ts_ms=i * CHUNK_MS,
                seq=i + 1,
                payload=pcm_s16le[i * CHUNK_BYTES:(i + 1) * CHUNK_BYTES],
                codec="pcm",
                pcm_ms=CHUNK_MS,
                sample_rate=SAMPLE_RATE,
            )
        )
        if ev is not None:
            events.append(ev)
    return events


def _read_wav_s16le(path: str) -> bytes:
    with wave.open(str(resolve_repo_path(path)), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"wav must be 16k mono s16le: {path}")
        return w.readframes(w.getnframes())


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="VAD smoke over wav（DP-3）")
    ap.add_argument("--wav", default="models/asr_paraformer/0.wav")
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args(argv)

    pcm = _read_wav_s16le(args.wav)
    pcm += b"\x00" * (SAMPLE_RATE // 2 * 2)  # 末尾 pad 0.5s 静音，收尾句可走 tail 收口
    events = stream_events(pcm, SentenceGate(vad=SileroVAD(), thr=args.thr))
    for ev in events:
        print(f"{ev.kind} sid={ev.sentence_id} ts_ms={ev.ts_ms:.0f}")
    print(f"events={len(events)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
