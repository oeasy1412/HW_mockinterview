"""ASR 引擎（sherpa_onnx 1.13.8）：三档工厂 + 每句一流 AsrEngine；recognizer 非线程安全，实例只在所属支路线程内用。"""
from __future__ import annotations

from collections import deque
from pathlib import Path


import numpy as np
import sherpa_onnx

from common.backends.types import AudioChunk, Transcription
from common.codec.audio import OpusDecoder
from common.codec.keypoints import CodecError
from common.schema.messages import unpack_audio_payload
from common.schema.placement import ASR_TIER
from common.util.clock import MonoClock


_SAMPLE_RATE = 16000

#: 离线档 VAD 前回看缓冲上限 1.5s@16k：覆盖 silero 开口滞后保语头；有界防 O(n²) 解码爆炸。
_PREBUF_SAMPLES = 24000
#: 回看缓冲灌流的有声块判定阈值（f32 [-1,1] RMS）：高于室内底噪、低于正常语音。
_PREBUF_RMS_THR = 0.01
_FEATURE_DIM = 80
#: close_sentence 收尾静音：3200 样本 @16k = 200ms（sherpa 冲刷用）。
_FLUSH_SAMPLES = 3200

# zipformer 检查点文件名（models/asr_zipformer14m/ 下平铺）。
_ZIPFORMER_FILES = {
    "encoder": "encoder-epoch-99-avg-1.int8.onnx",
    "decoder": "decoder-epoch-99-avg-1.int8.onnx",
    "joiner": "joiner-epoch-99-avg-1.int8.onnx",
}


class SherpaRecognizer:
    """sherpa_onnx recognizer 持有者 + 三档工厂；独立成类便于多引擎实例共享权重免重复加载。"""

    def __init__(
        self, tier: str, recognizer: sherpa_onnx.OnlineRecognizer | sherpa_onnx.OfflineRecognizer
    ) -> None:
        self.tier = tier
        self.recognizer = recognizer

    @classmethod
    def create(
        cls, tier: str, models_dir: Path | str, num_threads: int | None = None
    ) -> "SherpaRecognizer":
        """按 tier 加载 int8 模型。num_threads 缺省：paraformer=4 / zipformer=2 / sensevoice=2。"""
        directory = Path(models_dir)
        tokens = str(directory / "tokens.txt")
        if tier == "paraformer-large-int8":
            recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=tokens,
                encoder=str(directory / "encoder.int8.onnx"),
                decoder=str(directory / "decoder.int8.onnx"),
                num_threads=4 if num_threads is None else num_threads,
                sample_rate=_SAMPLE_RATE,
                feature_dim=_FEATURE_DIM,
                decoding_method="greedy_search",
                provider="cpu",
            )
        elif tier == "zipformer-zh-14M-int8":
            recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=tokens,
                encoder=str(directory / _ZIPFORMER_FILES["encoder"]),
                decoder=str(directory / _ZIPFORMER_FILES["decoder"]),
                joiner=str(directory / _ZIPFORMER_FILES["joiner"]),
                num_threads=2 if num_threads is None else num_threads,
                sample_rate=_SAMPLE_RATE,
                feature_dim=_FEATURE_DIM,
                decoding_method="greedy_search",
                provider="cpu",
            )
        elif tier == "sensevoice-small-int8":
            recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(directory / "model.int8.onnx"),
                tokens=tokens,
                num_threads=2 if num_threads is None else num_threads,
                sample_rate=_SAMPLE_RATE,
                feature_dim=_FEATURE_DIM,
                decoding_method="greedy_search",
                provider="cpu",
                language="auto",
                use_itn=True,
            )
        else:
            raise ValueError(f"unknown asr tier: {tier!r}, expected one of {ASR_TIER}")
        return cls(tier, recognizer)


class AsrEngine:
    """每句一流流式 ASR（ASRBackend Protocol，双端复用）；sentence_id 全程单调 +1 绝不归零，单线程使用。"""

    # 句生命周期：open_sentence() → transcribe(chunk)×N → close_sentence()；均幂等。

    def __init__(
        self,
        tier: str,
        models_dir: Path | str,
        num_threads: int | None = None,
        *,
        recognizer: SherpaRecognizer | None = None,
        clock: MonoClock | None = None,
    ) -> None:
        self.tier = tier
        # recognizer 可注入：预热池/测试共享已加载实例，免重复加载权重。
        self._rec = (
            recognizer
            if recognizer is not None
            else SherpaRecognizer.create(tier, models_dir, num_threads)
        )
        self._offline = isinstance(self._rec.recognizer, sherpa_onnx.OfflineRecognizer)
        self._clock = clock if clock is not None else MonoClock()
        self._sid = 0
        self._stream = None  # OnlineStream | OfflineStream（按档位二选一）
        self._last_text = ""
        # 离线档：VAD OPEN 前的块滚动暂存（保语头）；流式档恒空走惰性开句。
        self._prebuf: deque[tuple[int, np.ndarray]] = deque()
        self._prebuf_n = 0

    def open_sentence(self) -> int:
        if self._stream is not None:
            return self._sid
        self._stream = self._rec.recognizer.create_stream()
        # 离线档灌 VAD 前回看缓冲保语头；能量门限修剪（底噪前导会拖偏 fbank 归一化，实测 ≥1s 前导劣化整句）。
        if self._prebuf:
            segs = list(self._prebuf)
            self._prebuf.clear()
            self._prebuf_n = 0
            first = next((i for i, (_, s) in enumerate(segs)
                          if float(np.sqrt(np.mean(s * s))) > _PREBUF_RMS_THR),
                         len(segs) - 1)  # 全静音兜底：至少灌末块
            for sr, s in segs[max(0, first - 1):]:
                self._stream.accept_waveform(sr, s)
        else:
            self._prebuf_n = 0
        self._last_text = ""
        return self._sid

    def transcribe(self, chunk: AudioChunk) -> list[Transcription]:
        if self._stream is None:
            if self._offline:
                # 离线档：VAD OPEN 前块滚入有界回看缓冲保语头，open_sentence 时灌流。
                seg = self._payload_f32(chunk)
                self._prebuf.append((chunk.sample_rate, seg))
                self._prebuf_n += len(seg)
                while self._prebuf_n > _PREBUF_SAMPLES:
                    self._prebuf_n -= len(self._prebuf.popleft()[1])
                return []
            # 未显式开句先到音频（VAD OPEN 前静音块照发，保持 sherpa 时序）→ 惰性开句。
            self.open_sentence()
        assert self._stream is not None
        self._stream.accept_waveform(chunk.sample_rate, self._payload_f32(chunk))
        if self._offline:
            return []  # 离线档：句内无 partial，close_sentence 整句一次解码
        recognizer = self._rec.recognizer
        while recognizer.is_ready(self._stream):
            recognizer.decode_stream(self._stream)
        text = recognizer.get_result(self._stream)
        if text == self._last_text:
            return []
        self._last_text = text
        return [
            Transcription(
                text=text, final=False, sentence_id=self._sid, ts_ms=self._clock.now_ms()
            )
        ]

    def close_sentence(self) -> Transcription:
        if self._stream is None:
            # 幂等空 final：无在途句不推进 sid（重复 close/无音频收口兜底）。
            return Transcription(
                text="", final=True, sentence_id=self._sid, ts_ms=self._clock.now_ms()
            )
        if self._offline:
            self._rec.recognizer.decode_stream(self._stream)
            text = self._stream.result.text
        else:
            self._stream.accept_waveform(_SAMPLE_RATE, np.zeros(_FLUSH_SAMPLES, np.float32))
            self._stream.input_finished()
            recognizer = self._rec.recognizer
            while recognizer.is_ready(self._stream):
                recognizer.decode_stream(self._stream)
            text = recognizer.get_result(self._stream)
        out = Transcription(
            text=text, final=True, sentence_id=self._sid, ts_ms=self._clock.now_ms()
        )
        self._drop_stream()
        self._sid += 1
        return out

    def reset(self) -> None:
        """改订阅/迁移失败清解码状态；sentence_id +1 继续，绝不归零。"""
        self._drop_stream()
        self._sid += 1

    def _drop_stream(self) -> None:
        self._stream = None
        self._prebuf.clear()
        self._prebuf_n = 0
        self._last_text = ""

    def _payload_f32(self, chunk: AudioChunk) -> np.ndarray:
        """payload → f32 波形；opus 逐块新建解码器（冻结实现每次 decode 冲刷，实例一次性）。"""
        if chunk.codec == "pcm":
            pcm = np.frombuffer(chunk.payload, dtype="<i2")
        elif chunk.codec == "opus":
            decoded = OpusDecoder(sample_rate=chunk.sample_rate).decode(
                unpack_audio_payload(chunk.payload)
            )
            pcm = np.frombuffer(decoded, dtype="<i2")
        else:
            raise CodecError(f"unsupported audio codec: {chunk.codec!r}")
        return pcm.astype(np.float32) / 32768.0
