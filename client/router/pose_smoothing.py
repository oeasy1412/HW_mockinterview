"""姿态平滑与迁移交叉淡入（02 计划 §6.2）。

EmaSmoother：EMA 状态机，POSE_SYNC(0x13) 载荷 528B '<f4' 序列化，两端对称播种。
CrossfadeBuffer：迁移窗口渲染前混合（client 进程内，UI 只画最终值）——窗口内按 ts
就近(≤pair_tol_ms)配对 old/new 线性加权（new 权重 0→1），单源直达，窗口满→只留 new；
乱序防护：丢弃 frame_seq < last_rendered_seq-2 的迟到帧。
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from common.backends.types import validate_keypoints

KPT_SHAPE = (33, 4)
STATE_BYTES = 33 * 4 * 4  # 528B '<f4'

Src = Literal["old", "new"]


class EmaSmoother:
    """关键点 EMA 平滑；首帧 state=k 直通（不爬坡，避免从零飘入）。"""

    def __init__(self, alpha: float = 0.35) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.state: np.ndarray | None = None

    def update(self, k: np.ndarray) -> np.ndarray:
        """喂入一帧原始关键点，返回平滑值副本（内部 state 与调用方/消费方缓冲互不共享）。"""
        validate_keypoints(k)
        if self.state is None:
            self.state = k.astype(np.float32, copy=True)
        else:
            self.state = (self.alpha * k + (1.0 - self.alpha) * self.state).astype(
                np.float32, copy=False
            )
        return self.state.copy()

    def state_bytes(self) -> bytes:
        """当前状态 → 528B '<f4'（POSE_SYNC 载荷）；无状态 → RuntimeError。"""
        if self.state is None:
            raise RuntimeError("EmaSmoother has no state to serialize")
        return self.state.astype("<f4", copy=False).tobytes()

    @classmethod
    def from_bytes(cls, b: bytes, alpha: float) -> "EmaSmoother":
        """528B '<f4' → 播种的新平滑器（长度错 → ValueError）。"""
        if len(b) != STATE_BYTES:
            raise ValueError(f"EMA state must be {STATE_BYTES}B, got {len(b)}")
        s = cls(alpha=alpha)
        s.state = (
            np.frombuffer(b, dtype="<f4", count=KPT_SHAPE[0] * KPT_SHAPE[1])
            .reshape(KPT_SHAPE)
            .astype(np.float32, copy=True)
        )
        return s

    def reset(self) -> None:
        """清空状态（下一帧重新直通）。"""
        self.state = None


class CrossfadeBuffer:
    """迁移窗口双源混合：old/new 按 ts 就近配对线性加权，窗口后收敛单源 new。"""

    def __init__(self, window_ms: float = 300.0, pair_tol_ms: float = 40.0) -> None:
        if window_ms <= 0.0:
            raise ValueError(f"window_ms must be > 0, got {window_ms}")
        if pair_tol_ms < 0.0:
            raise ValueError(f"pair_tol_ms must be >= 0, got {pair_tol_ms}")
        self.window_ms = float(window_ms)
        self.pair_tol_ms = float(pair_tol_ms)
        self._t0: float | None = None  # 开窗时刻 = 首个 push 的 ts_ms
        self._closed = False  # 窗口满 → 只留 new
        self._last_rendered_seq: int | None = None
        self._pending: dict[str, tuple[float, np.ndarray]] = {}  # src → 最近一帧 (ts, k)

    def push(self, src: Src, k: np.ndarray, ts_ms: float, seq: int) -> np.ndarray | None:
        """进一帧，返回渲染值；迟到帧（seq < last_rendered_seq-2）/窗口满后的 old → None。

        配对：另一源最近一帧 |Δts| ≤ pair_tol_ms → 以 w=clamp(elapsed/window,0,1)
        混合（old 权重 1-w、new 权重 w）；无配对 → 单源直达原样返回。
        """
        if src not in ("old", "new"):
            raise ValueError(f'src must be "old" or "new", got {src!r}')
        validate_keypoints(k)
        if self._last_rendered_seq is not None and seq < self._last_rendered_seq - 2:
            return None  # 迟到帧丢弃
        if self._t0 is None:
            self._t0 = float(ts_ms)
        elapsed = float(ts_ms) - self._t0
        if not self._closed and elapsed >= self.window_ms:
            self._closed = True
        if self._closed:
            if src == "old":
                return None  # 窗口满 → 只留 new
            self._remember(src, k, ts_ms)
            self._mark_rendered(seq)
            return k
        w = min(max(elapsed / self.window_ms, 0.0), 1.0)
        other = self._pending.get("new" if src == "old" else "old")
        if other is not None and abs(float(ts_ms) - other[0]) <= self.pair_tol_ms:
            old_k, new_k = (other[1], k) if src == "new" else (k, other[1])
            rendered = ((1.0 - w) * old_k + w * new_k).astype(np.float32, copy=False)
        else:
            rendered = k  # 单源直达
        self._remember(src, k, ts_ms)
        self._mark_rendered(seq)
        return rendered

    def _remember(self, src: str, k: np.ndarray, ts_ms: float) -> None:
        self._pending[src] = (float(ts_ms), k)

    def _mark_rendered(self, seq: int) -> None:
        if self._last_rendered_seq is None or seq > self._last_rendered_seq:
            self._last_rendered_seq = int(seq)
