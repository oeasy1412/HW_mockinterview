"""common.backends — 三支路 Protocol + 数据类型 + 合成桩 + 契约测试基类。"""

from .base import ASRBackend, PoseBackend, ScoreBackend
from .contract import ASRBackendContract, PoseBackendContract, ScoreBackendContract
from .stub import (
    DEFAULT_RUBRICS,
    DEFAULT_SCRIPT,
    SyntheticASRBackend,
    SyntheticPoseBackend,
    SyntheticScoreBackend,
)
from .types import (
    AudioChunk,
    Frame,
    Keypoints,
    ScoreResult,
    Transcription,
    validate_keypoints,
)

__all__ = [
    "PoseBackend", "ASRBackend", "ScoreBackend",
    "Frame", "Keypoints", "AudioChunk", "Transcription", "ScoreResult",
    "validate_keypoints",
    "SyntheticPoseBackend", "SyntheticASRBackend", "SyntheticScoreBackend",
    "DEFAULT_SCRIPT", "DEFAULT_RUBRICS",
    "PoseBackendContract", "ASRBackendContract", "ScoreBackendContract",
]
