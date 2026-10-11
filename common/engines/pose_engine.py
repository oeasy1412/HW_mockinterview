"""PoseEngine：mediapipe Pose 封装（OQ2：双端复用同一批类，client/server 不得互相 import）。

冒烟参数原样：mp.solutions.pose.Pose(model_complexity=c, static_image_mode=False,
enable_segmentation=False, min_detection_confidence=0.5)，mediapipe==0.10.21。

线程亲和：一个实例只在单线程使用（mediapipe 约束）——采集推理线程 / server
解码线程各自持有独立实例，禁止跨线程共享。

retier = close + 重建（首帧含初始化，c2≈332ms，由迁移窗口延长规则吸收，02 计划 §6.2）。
"""

from __future__ import annotations

import time

import cv2
import mediapipe as mp
import numpy as np

from ..backends.types import validate_keypoints

VALID_COMPLEXITY = (0, 1, 2)


class PoseEngine:
    """单线程姿态推理引擎：estimate_bgr → (pts(33,4)f32 | None, infer_ms)。

    线程亲和：一个实例只在单线程使用（mediapipe 约束）。
    """

    def __init__(self, complexity: int) -> None:
        self._complexity = _check_complexity(complexity)
        self._pose = self._build(self._complexity)

    @staticmethod
    def _build(complexity: int):
        return mp.solutions.pose.Pose(
            model_complexity=int(complexity),
            static_image_mode=False,
            enable_segmentation=False,
            min_detection_confidence=0.5,
        )

    @property
    def complexity(self) -> int:
        return self._complexity

    def estimate_bgr(self, bgr: np.ndarray) -> tuple[np.ndarray | None, float]:
        """单帧推理：BGR→RGB→process；pose_landmarks 为 None → (None, infer_ms)。

        返回 (pts, infer_ms)：pts (33,4) float32 = x,y,z,visibility，np.clip 到 [0,1]
        （visibility 同），validate_keypoints 通过；infer_ms 覆盖整个调用（含色彩
        转换与 landmark 提取）。引擎已 close → RuntimeError。
        """
        if self._pose is None:
            raise RuntimeError("PoseEngine is closed")
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb)
        pose_lm = result.pose_landmarks
        pts: np.ndarray | None = None
        if pose_lm is not None:
            lm = pose_lm.landmark
            pts = np.empty((33, 4), dtype=np.float32)
            for i, p in enumerate(lm):
                pts[i, 0] = p.x
                pts[i, 1] = p.y
                pts[i, 2] = p.z
                pts[i, 3] = p.visibility
            np.clip(pts, 0.0, 1.0, out=pts)
            validate_keypoints(pts)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return pts, infer_ms

    def warmup(self, frames: int = 3) -> None:
        """灰帧跑 N 遍吸收首帧初始化；不产出统计（smoke 口径）。"""
        gray = np.full((480, 640, 3), 114, dtype=np.uint8)
        for _ in range(max(0, int(frames))):
            self.estimate_bgr(gray)

    def retier(self, complexity: int) -> None:
        """换档：close + 重建（首帧含初始化 ~332ms@c2，调用方吸收）。"""
        c = _check_complexity(complexity)
        self.close()
        self._complexity = c
        self._pose = self._build(c)

    def close(self) -> None:
        """释放底层 mediapipe 图；幂等。"""
        if self._pose is not None:
            self._pose.close()
            self._pose = None


def _check_complexity(complexity: int) -> int:
    c = int(complexity)
    if c not in VALID_COMPLEXITY:
        raise ValueError(f"complexity must be one of {VALID_COMPLEXITY}, got {complexity!r}")
    return c
