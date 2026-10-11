"""无模型合成桩（契约测试与路由器开发共用）。纯 numpy、random-free，确定性优先。"""

from __future__ import annotations

import math
from collections import deque
from typing import Mapping, Sequence

import numpy as np

from .types import AudioChunk, Frame, Keypoints, ScoreResult, Transcription, validate_keypoints

DEFAULT_SCRIPT: tuple[str, ...] = (
    "你好，请先做一个简短的自我介绍。",
    "请讲一个你解决过的最难的工程问题。",
    "你还有什么问题想问我们吗？",
)

DEFAULT_RUBRICS: dict[str, tuple[str, ...]] = {
    "q-self-intro": ("自我介绍", "项目", "团队"),
    "q-hard-problem": ("难点", "方案", "结果"),
}


def _raw_pose(frame_seq: int) -> np.ndarray:
    """确定性关键点：中心点 + frame_seq 正弦摆动（幅值 0.1，周期 30 帧）。"""
    pts = np.zeros((33, 4), dtype=np.float32)
    w = 2.0 * math.pi / 30.0
    cx = 0.5 + 0.1 * math.sin(w * frame_seq)
    cy = 0.5 + 0.1 * math.sin(w * frame_seq + math.pi / 3.0)
    pts[:, 0] = cx
    pts[:, 1] = cy
    pts[:, 2] = 0.5
    pts[:, 3] = 1.0
    return pts


class SyntheticPoseBackend:
    """确定性姿态桩：3 帧均值"伪 EMA"跟踪态，供 reset 语义验证。"""

    def __init__(self, *, fps: float = 30.0) -> None:
        self.fps = fps
        self._window: deque[np.ndarray] = deque(maxlen=3)

    def estimate(self, frame: Frame) -> Keypoints | None:
        self._window.append(_raw_pose(frame.frame_seq))
        pts = np.mean(np.stack(tuple(self._window)), axis=0).astype(np.float32)
        validate_keypoints(pts)
        return Keypoints(ts_ms=frame.ts_ms, frame_seq=frame.frame_seq, pts=pts)

    def warmup(self, frames: int = 3) -> None:
        """以内部合成帧预热跟踪窗，不产出统计。"""
        for seq in range(frames):
            self._window.append(_raw_pose(-1 - seq))

    def reset(self) -> None:
        self._window.clear()


class SyntheticASRBackend:
    """脚本分句 ASR 桩：每 100ms 音频吃 1 个字符；句尾吐 final 并自增 sentence_id；
    reset 清文本但 sentence_id 继续 +1（绝不归零）。"""

    def __init__(self, script: Sequence[str] = DEFAULT_SCRIPT) -> None:
        self._script = tuple(script)
        self._sentence_id = 0
        self._script_idx = 0
        self._cursor = 0
        self._text = ""
        self._open = False
        self._last_ts = 0.0

    def open_sentence(self) -> int:
        if not self._open:
            self._open = True
            self._cursor = 0
            self._text = ""
        return self._sentence_id

    def transcribe(self, chunk: AudioChunk) -> list[Transcription]:
        self._last_ts = chunk.ts_ms
        n = int(chunk.pcm_ms // 100)  # 100ms ≈ 1 字符
        if n <= 0:
            return []
        self.open_sentence()
        sentence = self._script[self._script_idx % len(self._script)]
        take = sentence[self._cursor : self._cursor + n]
        self._cursor += len(take)
        self._text += take
        if self._cursor >= len(sentence):
            out = Transcription(
                text=self._text, final=True, sentence_id=self._sentence_id, ts_ms=chunk.ts_ms
            )
            self._advance()
            return [out]
        return [
            Transcription(
                text=self._text, final=False, sentence_id=self._sentence_id, ts_ms=chunk.ts_ms
            )
        ]

    def close_sentence(self) -> Transcription:
        """提交当前句 final；无在途句为幂等空 final（不推进计数）。"""
        if not self._open:
            return Transcription(
                text="", final=True, sentence_id=self._sentence_id, ts_ms=self._last_ts
            )
        out = Transcription(
            text=self._text, final=True, sentence_id=self._sentence_id, ts_ms=self._last_ts
        )
        self._advance()
        return out

    def reset(self) -> None:
        """清空解码缓存；sentence_id 继续 +1，绝不归零。"""
        self._sentence_id += 1
        self._cursor = 0
        self._text = ""
        self._open = False

    def _advance(self) -> None:
        self._script_idx += 1
        self._cursor = 0
        self._text = ""
        self._open = False
        self._sentence_id += 1


class SyntheticScoreBackend:
    """关键词命中评分桩：rubric_id → 关键词表；确定性伪维度分。句缓冲跨 score 累积，reset 清空。"""

    def __init__(self, rubrics: Mapping[str, Sequence[str]] | None = None) -> None:
        self._rubrics: dict[str, tuple[str, ...]] = (
            {k: tuple(v) for k, v in rubrics.items()}
            if rubrics is not None
            else dict(DEFAULT_RUBRICS)
        )
        self._buffer = ""

    def score(self, answer: str, rubric_id: str) -> ScoreResult:
        self._buffer += answer
        text = self._buffer
        keywords = self._rubrics.get(rubric_id, ())
        choice = [k for k in keywords if k in text]
        off_topic = not choice
        confidence = min(1.0, 0.4 + 0.2 * len(choice))
        return ScoreResult(
            sentence_id=0,
            choice=choice,
            score={
                "accuracy": 3.0 + float(len(choice)),
                "fluency": 3.5,
                "relevance": 4.0 if not off_topic else 2.0,
            },
            off_topic=off_topic,
            confidence=confidence,
            engine="rubric",
        )

    def reset(self) -> None:
        self._buffer = ""
