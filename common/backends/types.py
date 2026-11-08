"""backends 数据类型：三支路线上/边界数据类。numpy 仅做断言，不拷贝。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(slots=True, frozen=True)
class Frame:
    ts_ms: float  # MonoClock 采集时刻
    frame_seq: int  # 全程连续（ID 连续性口径）
    jpeg: bytes  # JPEG 编码载荷（common/codec/jpeg.py 产出）
    width: int
    height: int


@dataclass(slots=True, frozen=True)
class Keypoints:
    ts_ms: float
    frame_seq: int
    pts: np.ndarray  # (33,4) float32：x,y,z,visibility；坐标 [0,1] 归一化（与分辨率解耦）
    # 原始载荷 528B/帧 ≈0.127 Mbps@30fps（上行带宽表锚点）


@dataclass(slots=True, frozen=True)
class AudioChunk:
    ts_ms: float
    seq: int
    payload: bytes
    codec: Literal["opus", "pcm"]  # "pcm" = 256kbps 对照档不编码
    pcm_ms: float  # 块内 PCM 时长（RTF 分母）
    sample_rate: int = 16000  # 16k mono s16le


@dataclass(slots=True, frozen=True)
class Transcription:
    text: str
    final: bool  # final+sentence_id 供字幕锚定去重（零回跳语义）
    sentence_id: int  # 全程单调，reset() 不重置
    ts_ms: float


@dataclass(slots=True, frozen=True)
class ScoreResult:
    sentence_id: int
    choice: list[str]  # 采分点命中标签（laya 返回字符串标签，UI 直接消费）
    score: dict[str, float]  # 维度分（laya score 题型期望分；1-5 制映射待数值校准后固化）
    off_topic: bool  # 回答错误判定：偏题或客观事实错误（概率 > 该题阈值）
    confidence: float  # [0,1]；低置信 → 上层触发复核
    engine: Literal["laya-322M", "rubric"]
    wrong_prob: float = 0.0  # "回答错误"概率（偏题或事实错误），UI/日志展示用
    rubric_id: str = ""  # 评分口径题（dispatcher 盖章）；换题竞态下据此归属到正确题目


def validate_keypoints(pts: np.ndarray) -> None:
    """shape==(33,4)、float32、x/y/visibility∈[0,1]；违反 → ValueError。"""
    if pts.shape != (33, 4):
        raise ValueError(f"keypoints shape must be (33, 4), got {pts.shape}")
    if pts.dtype != np.float32:
        raise ValueError(f"keypoints dtype must be float32, got {pts.dtype}")
    if pts.size and (pts[:, 0].min() < 0.0 or pts[:, 0].max() > 1.0):
        raise ValueError("keypoints x out of [0,1]")
    if pts.size and (pts[:, 1].min() < 0.0 or pts[:, 1].max() > 1.0):
        raise ValueError("keypoints y out of [0,1]")
    if pts.size and (pts[:, 3].min() < 0.0 or pts[:, 3].max() > 1.0):
        raise ValueError("keypoints visibility out of [0,1]")
