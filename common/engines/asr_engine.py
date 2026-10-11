"""流式 ASR 引擎（sherpa_onnx 1.13.8 OnlineRecognizer，02 计划 DP-W2）。

- SherpaRecognizer.create：双档工厂（paraformer-large-int8 / zipformer-zh-14M-int8）。
  1.13.8 构造参数名就是 encoder=/decoder=（旧示例的 paraformer= 已废弃）。
- AsrEngine：每句一流（open → transcribe×N → close），实现 ASRBackend Protocol。
  句内累计文本变化才吐 partial；close_sentence 冲刷 200ms 收尾静音 + input_finished。

线程口径：recognizer/stream 非线程安全——一个 AsrEngine 实例只在所属支路的
单线程内使用（client BranchRouter 音频线程 / server AsrHost 解码线程）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sherpa_onnx

from common.backends.types import AudioChunk, Transcription
from common.codec.audio import OpusDecoder
from common.codec.keypoints import CodecError
from common.schema.messages import unpack_audio_payload
from common.util.clock import MonoClock

#: 02 计划 §0 档位串：asr 支路合法 tier。
ASR_TIERS: tuple[str, ...] = ("paraformer-large-int8", "zipformer-zh-14M-int8")

_SAMPLE_RATE = 16000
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
    """sherpa_onnx.OnlineRecognizer 持有者 + 双档工厂。

    recognizer 属性供 AsrEngine 调 create_stream/is_ready/decode_stream/get_result；
    独立成类是为了测试/预热可以只建一次 recognizer、多引擎实例共享（免重复加载权重）。
    """

    def __init__(self, tier: str, recognizer: sherpa_onnx.OnlineRecognizer) -> None:
        self.tier = tier
        self.recognizer = recognizer

    @classmethod
    def create(
        cls, tier: str, models_dir: Path | str, num_threads: int | None = None
    ) -> "SherpaRecognizer":
        """按 tier 加载 int8 模型。num_threads 缺省：paraformer=4 / zipformer=2（冒烟口径）。"""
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
        else:
            raise ValueError(f"unknown asr tier: {tier!r}, expected one of {ASR_TIERS}")
        return cls(tier, recognizer)


class AsrEngine:
    """每句一流流式 ASR（ASRBackend Protocol 实现体，双端复用）。

    句生命周期：open_sentence() → transcribe(chunk)×N → close_sentence()。
    - open_sentence 幂等：已在句中原样返回当前 sentence_id。
    - transcribe 句内累计文本与上次相同 → 返回 []（零增量）；变化 → 单条 partial。
    - close_sentence 无在途句 → 幂等空 final（text=""，同 sid，不推进）。
    - sentence_id 全程单调：close/reset 各 +1，绝不归零（迁移/重连零重置口径）。

    单线程使用：实例只在所属支路线程内调用（docstring 口径见模块头）。
    """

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
        self._clock = clock if clock is not None else MonoClock()
        self._sid = 0
        self._stream: sherpa_onnx.OnlineStream | None = None
        self._last_text = ""

    def open_sentence(self) -> int:
        if self._stream is not None:
            return self._sid
        self._stream = self._rec.recognizer.create_stream()
        self._last_text = ""
        return self._sid

    def transcribe(self, chunk: AudioChunk) -> list[Transcription]:
        if self._stream is None:
            # 未显式开句先到音频（VAD OPEN 前静音块照发，保持 sherpa 时序）→ 惰性开句。
            self.open_sentence()
        assert self._stream is not None
        self._stream.accept_waveform(chunk.sample_rate, self._payload_f32(chunk))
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
        self._last_text = ""

    def _payload_f32(self, chunk: AudioChunk) -> np.ndarray:
        """payload → f32 波形。pcm = 16k mono s16le /32768；opus = 组包 → 按块解码。

        codec 冻结实现（common/codec/audio.OpusDecoder）每次 decode 都冲刷重采样器
        （图 EOF，实例一次性）——故逐块新建解码器；实测与整段一次性解码的 ASR 文本
        等价（0.wav 2/2.5/3s 对照），每块构建开销亚毫秒。
        """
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
