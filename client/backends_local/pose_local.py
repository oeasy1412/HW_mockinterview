"""LocalPoseBackend：本地 mediapipe 姿态后端（实现 PoseBackend Protocol）。

Frame.jpeg → decode_jpeg → PoseEngine.estimate_bgr → Keypoints；无人形 → None。
EMA 平滑状态由 router（EmaSmoother）持有，此处 reset() 为空操作。
"""

from __future__ import annotations

from common.backends.types import Frame, Keypoints
from common.codec.jpeg import decode_jpeg
from common.engines.pose_engine import VALID_COMPLEXITY, PoseEngine

_TIER_BY_COMPLEXITY = {c: f"c{c}" for c in VALID_COMPLEXITY}


class LocalPoseBackend:
    """单线程本地姿态后端；tier ∈ {"c0","c1","c2"}（complexity 可传 "c0"/"c1"/"c2" 或 int）。"""

    def __init__(self, complexity: int | str) -> None:
        complexity_i, self._tier = _parse_tier(complexity)
        self._engine = PoseEngine(complexity_i)
        self.last_infer_ms: float = 0.0  # 最近一帧 infer_ms（0x11 meta 用；estimate 侧可读）

    @property
    def tier(self) -> str:
        return self._tier

    def estimate(self, frame: Frame) -> Keypoints | None:
        bgr = decode_jpeg(frame.jpeg)
        pts, infer_ms = self._engine.estimate_bgr(bgr)
        self.last_infer_ms = infer_ms
        if pts is None:
            return None
        return Keypoints(ts_ms=frame.ts_ms, frame_seq=frame.frame_seq, pts=pts)

    def warmup(self, frames: int = 3) -> None:
        self._engine.warmup(frames)

    def reset(self) -> None:
        """迁移收敛后败者侧调用；EMA 状态由 router 持有，此处空操作。"""

    def close(self) -> None:
        self._engine.close()


def _parse_tier(complexity: int | str) -> tuple[int, str]:
    if isinstance(complexity, str):
        t = complexity.strip().lower()
        if t not in _TIER_BY_COMPLEXITY.values():
            raise ValueError(f'tier must be "c0"/"c1"/"c2", got {complexity!r}')
        return int(t[1]), t
    c = int(complexity)
    if c not in _TIER_BY_COMPLEXITY:
        raise ValueError(f"complexity must be one of {VALID_COMPLEXITY}, got {complexity!r}")
    return c, _TIER_BY_COMPLEXITY[c]


