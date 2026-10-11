"""T4 验收：合成桩过三组契约（本地/远程桩同签名机制的演示样板）。"""

from __future__ import annotations

from common.backends import (
    ASRBackendContract,
    PoseBackendContract,
    ScoreBackendContract,
    SyntheticASRBackend,
    SyntheticPoseBackend,
    SyntheticScoreBackend,
)


class TestSynthPose(PoseBackendContract):
    def make_backend(self) -> SyntheticPoseBackend:
        return SyntheticPoseBackend()


class TestSynthASR(ASRBackendContract):
    def make_backend(self) -> SyntheticASRBackend:
        return SyntheticASRBackend()


class TestSynthScore(ScoreBackendContract):
    def make_backend(self) -> SyntheticScoreBackend:
        return SyntheticScoreBackend()
