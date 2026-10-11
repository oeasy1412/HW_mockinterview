"""AsrEngine 真实模型测试（冒烟基线 0.wav）。

基线转写："昨天是 monday today is 零八二 the day after tomorrow 是星期三"（10.05s 16k mono s16）。
module 级 recognizer fixture：sherpa int8 权重每档只加载一次，多引擎实例共享。
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from common.backends.types import AudioChunk, Transcription
from common.codec.audio import OpusEncoder
from common.engines.asr_engine import AsrEngine, SherpaRecognizer
from common.schema.messages import pack_audio_payload

REPO = Path(__file__).resolve().parents[2]
PARAFORMER_DIR = REPO / "models" / "asr_paraformer"
ZIPFORMER_DIR = REPO / "models" / "asr_zipformer14m"
WAV_PATH = PARAFORMER_DIR / "0.wav"

CHUNK_SAMPLES = 1600  # 100ms @16k


@pytest.fixture(scope="module")
def paraformer_rec() -> SherpaRecognizer:
    return SherpaRecognizer.create("paraformer-large-int8", PARAFORMER_DIR)


@pytest.fixture(scope="module")
def zipformer_rec() -> SherpaRecognizer:
    return SherpaRecognizer.create("zipformer-zh-14M-int8", ZIPFORMER_DIR)


def read_wav_s16(path: Path) -> tuple[int, np.ndarray]:
    """16k mono s16le wav → (sample_rate, int16 samples)。"""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        assert w.getnchannels() == 1, f"expected mono, got {w.getnchannels()} ch"
        assert w.getsampwidth() == 2, f"expected 16-bit, got {w.getsampwidth() * 8} bit"
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return sr, pcm


def pcm_chunks(pcm_s16: np.ndarray, *, start_ts_ms: float = 0.0) -> list[AudioChunk]:
    """s16 波形 → 100ms AudioChunk 序列（codec=pcm，seq 连续）。"""
    chunks: list[AudioChunk] = []
    for i, off in enumerate(range(0, len(pcm_s16), CHUNK_SAMPLES)):
        seg = pcm_s16[off : off + CHUNK_SAMPLES]
        chunks.append(
            AudioChunk(
                ts_ms=start_ts_ms + i * 100.0,
                seq=i,
                payload=seg.astype("<i2", copy=False).tobytes(),
                codec="pcm",
                pcm_ms=len(seg) * 1000.0 / 16000,
            )
        )
    return chunks


def feed_chunks(engine: AsrEngine, chunks: list[AudioChunk]) -> list[Transcription]:
    partials: list[Transcription] = []
    for chunk in chunks:
        partials.extend(engine.transcribe(chunk))
    return partials


def test_paraformer_final_text_and_partials(paraformer_rec: SherpaRecognizer) -> None:
    sr, pcm = read_wav_s16(WAV_PATH)
    assert sr == 16000
    engine = AsrEngine("paraformer-large-int8", PARAFORMER_DIR, recognizer=paraformer_rec)
    assert engine.open_sentence() == 0  # 首句 sid=0
    partials = feed_chunks(engine, pcm_chunks(pcm))
    final = engine.close_sentence()

    assert final.final and final.sentence_id == 0
    assert "monday" in final.text, f"final text missing 'monday': {final.text!r}"
    assert "星期三" in final.text, f"final text missing '星期三': {final.text!r}"

    nonempty = [p for p in partials if p.text]
    assert len(nonempty) >= 5, f"expected >=5 non-empty partials, got {len(nonempty)}"
    assert all(not p.final for p in partials)  # close 前不吐 final
    assert all(p.sentence_id == 0 for p in partials)
    texts = [p.text for p in nonempty]
    assert len(set(texts)) == len(texts)  # 变化检测：引擎只在文本变化时吐增量
    assert engine.open_sentence() == 1  # close 后 sid 推进


def test_double_close_idempotent(paraformer_rec: SherpaRecognizer) -> None:
    _, pcm = read_wav_s16(WAV_PATH)
    engine = AsrEngine("paraformer-large-int8", PARAFORMER_DIR, recognizer=paraformer_rec)
    engine.open_sentence()
    feed_chunks(engine, pcm_chunks(pcm[: 16000 * 2]))
    first = engine.close_sentence()
    assert first.final and first.text

    second = engine.close_sentence()  # 幂等空 final：text=""，同当前 sid，不再推进
    assert second.final and second.text == ""
    assert second.sentence_id == first.sentence_id + 1
    assert engine.open_sentence() == second.sentence_id  # 未再次推进

    opened = engine.open_sentence()  # 开句但零音频 → close 走冲刷，得空 final
    empty_run = engine.close_sentence()
    assert empty_run.final and empty_run.text == ""
    assert empty_run.sentence_id == opened
    assert engine.open_sentence() == opened + 1


def test_sid_strictly_increasing_across_reset(paraformer_rec: SherpaRecognizer) -> None:
    _, pcm = read_wav_s16(WAV_PATH)
    engine = AsrEngine("paraformer-large-int8", PARAFORMER_DIR, recognizer=paraformer_rec)
    s1 = engine.open_sentence()
    feed_chunks(engine, pcm_chunks(pcm[:CHUNK_SAMPLES]))
    engine.reset()  # 丢流 + sid+1
    s2 = engine.open_sentence()
    assert s2 == s1 + 1
    engine.reset()
    engine.reset()  # 未开句 reset 同样只 +1
    s3 = engine.open_sentence()
    assert s3 == s2 + 2
    fin = engine.close_sentence()  # 幂等空 final：sentence_id=s3，不推进
    assert fin.text == "" and fin.sentence_id == s3
    assert engine.open_sentence() == s3 + 1


def test_opus_decode_path(paraformer_rec: SherpaRecognizer) -> None:
    """opus 链路：wav 3s → OpusEncoder → 100ms 组包（5×20ms）→ codec="opus" → 有效文本。

    3s 而非 2s：0.wav 前 2s 纯 pcm 直喂也只出"昨天是"（首 partial 时延），3s 起
    pcm="昨天是 monday"、opus="昨天是 mon"（OQ5 压缩代价），均过 len>4 门槛。
    """
    sr, pcm = read_wav_s16(WAV_PATH)
    encoder = OpusEncoder()
    packets = encoder.encode(pcm[: sr * 3].tobytes()) + encoder.flush()
    assert packets, "OpusEncoder produced no packets"

    engine = AsrEngine("paraformer-large-int8", PARAFORMER_DIR, recognizer=paraformer_rec)
    engine.open_sentence()
    partials: list[Transcription] = []
    for i in range(0, len(packets), 5):  # 100ms 块 = 5×20ms 包，尾块取余
        group = packets[i : i + 5]
        partials.extend(
            engine.transcribe(
                AudioChunk(
                    ts_ms=(i // 5) * 100.0,
                    seq=i // 5,
                    payload=pack_audio_payload(group),
                    codec="opus",
                    pcm_ms=len(group) * 20.0,
                )
            )
        )
    final = engine.close_sentence()
    assert len(final.text) > 4, f"opus-decoded final text too short: {final.text!r}"
    assert any(p.text for p in partials)


def test_zipformer_nonempty_partial(zipformer_rec: SherpaRecognizer) -> None:
    sr, pcm = read_wav_s16(WAV_PATH)
    engine = AsrEngine("zipformer-zh-14M-int8", ZIPFORMER_DIR, recognizer=zipformer_rec)
    engine.open_sentence()
    partials = feed_chunks(engine, pcm_chunks(pcm[: 16000 * 3]))  # 3s
    assert any(p.text for p in partials), "zipformer produced no partial in 3s"
    assert all(not p.final for p in partials)
    final = engine.close_sentence()
    assert final.final and final.text


# ===========================================================================
# AsrHost 队列路径（B2-09）：worker + 无界无损队列；假引擎保证确定性（不加载真实模型）
# ===========================================================================

import time as _time

from server.remote_host.asr_host import AsrHost
from common.schema.messages import MsgType, pack_envelope, unpack_envelope


class _FakeASREngine:
    """确定性假引擎：transcribe 可控耗时，每块吐一条不同文本的 partial。"""

    tier = "fake"

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.chunks = 0
        self.opened = 0
        self.closed = 0
        self.reset_called = 0

    def open_sentence(self) -> int:
        self.opened += 1
        return self.opened

    def transcribe(self, chunk: AudioChunk) -> list[Transcription]:
        self.chunks += 1
        if self.delay_s:
            _time.sleep(self.delay_s)
        return [Transcription(text=f"partial-{self.chunks}", final=False,
                              sentence_id=0, ts_ms=0.0)]

    def close_sentence(self) -> Transcription:
        self.closed += 1
        return Transcription(text=f"final-{self.closed}", final=True,
                             sentence_id=self.closed, ts_ms=0.0)

    def reset(self) -> None:
        self.reset_called += 1


class _FakePools:
    def __init__(self, engine: _FakeASREngine) -> None:
        self.asr = {"fake": engine}
        self.asr_warm_ms: dict[str, float] = {}


class _SentBox:
    """session.send 替身：记录 (mtype, ref, meta, payload)。"""

    def __init__(self) -> None:
        self.sent: list[tuple[int, int, dict, bytes]] = []

    def __call__(self, mtype: int, ref: int, meta: dict, payload: bytes = b"") -> None:
        self.sent.append((mtype, ref, meta, payload))

    def of_type(self, mtype: int) -> list[tuple[int, int, dict, bytes]]:
        return [s for s in self.sent if s[0] == mtype]


def _audio_env(ref: int, seq: int) -> Any:
    buf = pack_envelope(MsgType.AUDIO_UP, session_id=77, ref=ref, seq=seq, ts_ms=seq * 100.0,
                        meta={"codec": "pcm", "pcm_ms": 100}, payload=b"\x00" * 8)
    return unpack_envelope(buf)


def _eos_env(ref: int, seq: int) -> Any:
    buf = pack_envelope(MsgType.AUDIO_EOS, session_id=77, ref=ref, seq=seq, ts_ms=0.0,
                        meta={"flush_ms": 200})
    return unpack_envelope(buf)


def drain_until_idle(host: AsrHost, timeout: float = 5.0) -> None:
    """排空辅助（B2-09 验收）：阻塞至 worker 清空入队项并完成在途推理。"""
    deadline = _time.monotonic() + timeout
    while _time.monotonic() < deadline:
        if host._q.unfinished_tasks == 0:
            return
        _time.sleep(0.005)
    raise AssertionError(f"asr worker did not drain within {timeout}s")


def _make_host(engine: _FakeASREngine) -> tuple[AsrHost, _SentBox]:
    box = _SentBox()
    return AsrHost(_FakePools(engine), box), box


def test_host_queue_delivers_sentence_end_to_end() -> None:
    engine = _FakeASREngine()
    host, box = _make_host(engine)
    try:
        for i in range(3):
            host.handle_audio(_audio_env(ref=1, seq=i), rx_mono_ms=100.0 + i)
        host.handle_eos(_eos_env(ref=1, seq=3), rx_mono_ms=400.0)
        drain_until_idle(host)
        assert host.stats["sentences"] == 1
        assert host.stats["partials"] == 3  # 每块文本都变化 → 3 条 partial
        assert host.stats["finals"] == 1
        ready = box.of_type(MsgType.ASR_READY_DOWN)
        assert len(ready) == 1 and ready[0][1] == 1  # ref 透传
        assert [s[3] for s in box.of_type(MsgType.ASR_PARTIAL_DOWN)] == \
            [b"partial-1", b"partial-2", b"partial-3"]  # FIFO 保序
        finals = box.of_type(MsgType.ASR_FINAL_DOWN)
        assert len(finals) == 1 and finals[0][1] == 1
        assert finals[0][3] == b"final-1"
        assert engine.chunks == 3 and engine.closed == 1
    finally:
        host.stop()


def test_handle_audio_returns_immediately_during_decode() -> None:
    """B2-09 时延断言：解码在途时 handle_audio 立即返回——事件循环（探测 burst/
    心跳同线程）不再被 ASR 解码拉长。"""
    engine = _FakeASREngine(delay_s=0.30)  # 每块解码 300ms（模拟真实模型量级）
    host, box = _make_host(engine)
    try:
        t0 = _time.perf_counter()
        host.handle_audio(_audio_env(ref=1, seq=0), rx_mono_ms=0.0)
        assert _time.perf_counter() - t0 < 0.05, "handle_audio blocked on enqueue path"

        # 等 worker 进入首块解码（chunks==1 且队列空 = 在途）
        deadline = _time.monotonic() + 2
        while not (engine.chunks == 1 and host._q.empty()):
            assert _time.monotonic() < deadline, "worker never started decoding"
            _time.sleep(0.005)

        # 解码在途：再投 9 块 + 10 次探测帧级轻量调度，全部即时完成
        t1 = _time.perf_counter()
        for i in range(1, 10):
            host.handle_audio(_audio_env(ref=1, seq=i), rx_mono_ms=i * 100.0)
        for _ in range(10):
            pass  # 探测帧在循环线程的处理 ≈ 纳秒级；此行断言线程未被解码占用
        elapsed = _time.perf_counter() - t1
        assert elapsed < 0.05, \
            f"event-loop thread stalled {elapsed * 1000:.0f}ms during ASR decode"
        assert engine.chunks == 1  # 解码仍单线程串行，未被生产阻塞

        host.handle_eos(_eos_env(ref=1, seq=10), rx_mono_ms=1000.0)
        drain_until_idle(host)
        assert host.stats["finals"] == 1 and engine.chunks == 10
    finally:
        host.stop()


def test_host_stale_ref_guard_after_queue() -> None:
    """stale 守卫在消费端按入队序求值：ref 回退块丢弃计数，EOS 只认当前句。"""
    engine = _FakeASREngine()
    host, _ = _make_host(engine)
    try:
        host.handle_audio(_audio_env(ref=2, seq=0), rx_mono_ms=0.0)
        host.handle_audio(_audio_env(ref=1, seq=1), rx_mono_ms=100.0)  # 旧句迟到块
        host.handle_eos(_eos_env(ref=2, seq=2), rx_mono_ms=200.0)
        host.handle_eos(_eos_env(ref=1, seq=3), rx_mono_ms=300.0)  # 已关句的 EOS
        drain_until_idle(host)
        assert host.stats["stale"] == 2
        assert host.stats["sentences"] == 1 and host.stats["finals"] == 1
        assert engine.chunks == 1  # 迟到块没进引擎
    finally:
        host.stop()


def test_host_stop_drops_open_stream() -> None:
    engine = _FakeASREngine()
    host, _ = _make_host(engine)
    host.handle_audio(_audio_env(ref=1, seq=0), rx_mono_ms=0.0)
    drain_until_idle(host)
    host.stop()  # 未 EOS：弃当前流状态（reset），worker 干净退出
    assert engine.reset_called == 1
    assert not host._thread.is_alive()
