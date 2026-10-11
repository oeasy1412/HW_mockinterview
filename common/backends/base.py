"""backends 三支路 Protocol（D6/OQ1 裁决签名）。

- estimate(frame) -> Optional[Keypoints]（无人形 → None）
- transcribe(chunk) -> list[Transcription]（流式增量，一次可能 0~N 条）
- 句生命周期显式 open_sentence()/close_sentence()（原 flush 语义并入 close_sentence）
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .types import AudioChunk, Frame, Keypoints, ScoreResult, Transcription


@runtime_checkable
class PoseBackend(Protocol):
    def estimate(self, frame: Frame) -> Keypoints | None:
        """单帧关键点估计；未检出人形返回 None。"""
        ...

    def warmup(self, frames: int = 3) -> None:
        """首帧预热（smoke 口径），不产出统计。"""
        ...

    def reset(self) -> None:
        """迁移窗口收敛后败者侧调用；清空跟踪状态。"""
        ...


@runtime_checkable
class ASRBackend(Protocol):
    def open_sentence(self) -> int:
        """显式开始新句（VAD 断句/改订阅触发），返回本句 sentence_id；已在句中则原样返回。"""
        ...

    def transcribe(self, chunk: AudioChunk) -> list[Transcription]:
        """流式增量 partial/final；返回 0~N 条（短块可能无产出）。"""
        ...

    def close_sentence(self) -> Transcription:
        """提交当前句 final（等价 input_finished，sherpa 1.13 语义）；无在途句为幂等空 final。"""
        ...

    def reset(self) -> None:
        """改订阅后清空解码缓存；sentence_id 继续 +1，绝不归零。"""
        ...


@runtime_checkable
class ScoreBackend(Protocol):
    def score(self, answer: str, rubric_id: str) -> ScoreResult:
        """整句答案评分。"""
        ...

    def reset(self) -> None:
        """句边界切换后清空句缓冲。"""
        ...
