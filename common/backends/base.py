"""backends 三支路 Protocol：策略模式接缝，本地引擎/远程桩/合成桩同签名可互换，等价性由 contract.py 保证。"""
from __future__ import annotations
from typing import Protocol, runtime_checkable
from .types import AudioChunk, Frame, Keypoints, ScoreResult, Transcription

@runtime_checkable
class PoseBackend(Protocol):
    def estimate(self, frame: Frame) -> Keypoints | None:
        """单帧关键点分析；未检出人形返回 None。"""
    def warmup(self, frames: int = 3) -> None:
        """首帧预热引擎，不产出统计。"""
    def reset(self) -> None:
        """切换引擎并结束新旧交替后调用，清空上一套引擎的跟踪状态。"""

@runtime_checkable
class ASRBackend(Protocol):
    def open_sentence(self) -> int:
        """显式开始新句的语音识别（VAD语音活动检测断句或改订阅触发），返回本句 sentence_id 编号。"""
    def transcribe(self, chunk: AudioChunk) -> list[Transcription]:
        """流式增量 partial/final，返回若干条中间结果或最终结果（短块可能无产出）。"""
    def close_sentence(self) -> Transcription:
        """提交当前句 final（若无正在识别的句子返回空文本，可安全重复调用）。"""
    def reset(self) -> None:
        """切换引擎或改订阅后清空解码缓存；sentence_id 继续 +1，不归零。"""

@runtime_checkable
class ScoreBackend(Protocol):
    def score(self, answer: str, rubric_id: str) -> ScoreResult:
        """对一整句回答按评分。"""
    def reset(self) -> None:
        """切换引擎时，清空句子评分缓冲。"""
