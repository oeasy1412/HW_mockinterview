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
