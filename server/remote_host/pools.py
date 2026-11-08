"""EnginePools —— server 端三支路引擎池（构造即预热、按 tier 换指针；引擎单线程使用约束）。
真实引擎失败→合成桩兜底；踩坑：引擎进程级共享，max_sessions>1 前必须先按会话实例化引擎、Prober 分桶、applier 会话路由。
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from typing import Any

from common.util.config import resolve_repo_path
from common.util.logging import get_logger

log = get_logger("dataplane.pools")

PoseTier = str  # "c0"|"c1"|"c2"
AsrTier = str  # "paraformer-large-int8"|"zipformer-zh-14M-int8"
ScoreTier = str  # "laya-322M"|"rubric"

POSE_COMPLEXITY = {"c0": 0, "c1": 1, "c2": 2}


def _stub_warn(kind: str, err: BaseException) -> None:
    log.warning("%s real engine unavailable (%s: %s) -> synthetic stub fallback",
                kind, type(err).__name__, err)


class _StubPoseEngine:
    """SyntheticPoseBackend 的 bgr 适配（跳过 JPEG 解码，确定性输出）。"""

    tier = "stub"

    def __init__(self, complexity: int) -> None:
        from common.backends.stub import SyntheticPoseBackend
        self._stub = SyntheticPoseBackend()

    def estimate_bgr(self, bgr: Any, ts_ms: float = 0.0, frame_seq: int = 0):
        frame = type("F", (), {"ts_ms": ts_ms, "frame_seq": frame_seq,
                               "jpeg": b"", "width": 0, "height": 0})()
        k = self._stub.estimate(frame)
        return (k.pts if k is not None else None), 0.0

    def warmup(self, frames: int = 3) -> None:
        return None

    def close(self) -> None:
        return None


class EnginePools:
    """三支路 tier → 引擎实例。构造即预热（进程启动期，阻塞）。"""

    def __init__(
        self,
        *,
        paraformer_dir: str = "models/asr_paraformer",
        zipformer_dir: str = "models/asr_zipformer14m",
        laya_dir: str = "models/laya_multilingual/laya",
        rubrics_dir: str = "configs/rubrics",
        pose_tiers: tuple[str, ...] = ("c1", "c2"),
        # 部署配置，非协议真相：tier 串协议真相在 common/schema/placement
        asr_tiers: tuple[str, ...] = ("paraformer-large-int8", "zipformer-zh-14M-int8"),
        score_tiers: tuple[str, ...] = ("laya-322M", "rubric"),
        paraformer_threads: int = 4,
        zipformer_threads: int = 2,
        preload_laya: bool = True,
        prefer_stub: bool = False,
    ) -> None:
        self.prefer_stub = prefer_stub
        self.pose: dict[PoseTier, Any] = {}
        self.asr: dict[AsrTier, Any] = {}
        self.score: dict[ScoreTier, Any] = {}
        self.pose_warm_ms: dict[PoseTier, float] = {}
        self.asr_warm_ms: dict[AsrTier, float] = {}
        self.rubrics: Any = None
        self._lock = threading.Lock()
        self._models = {
            "paraformer_dir": paraformer_dir, "zipformer_dir": zipformer_dir,
            "laya_dir": laya_dir, "rubrics_dir": rubrics_dir,
            "paraformer_threads": paraformer_threads, "zipformer_threads": zipformer_threads,
        }

        for tier in pose_tiers:
            t0 = time.perf_counter()
            self.pose[tier] = self._make_pose(tier)
            self.pose_warm_ms[tier] = (time.perf_counter() - t0) * 1000
        for tier in asr_tiers:
            t0 = time.perf_counter()
            self.asr[tier] = self._make_asr(tier)
            self.asr_warm_ms[tier] = (time.perf_counter() - t0) * 1000
        if preload_laya:
            for tier in score_tiers:
                self.score[tier] = self._make_score(tier)  # laya 冷加载 ~9s 在此消化
        else:
            for tier in score_tiers:
                if tier == "rubric":
                    self.score[tier] = self._make_score(tier)

    # ------------------------------------------------------------------ factories

    def _make_pose(self, tier: str) -> Any:
        if not self.prefer_stub:
            try:
                from common.engines.pose_engine import PoseEngine
                eng = PoseEngine(POSE_COMPLEXITY[tier])
                eng.warmup(frames=1)
                return eng
            except Exception as e:  # noqa: BLE001 - 引擎缺失/模型缺失都走桩
                _stub_warn(f"pose[{tier}]", e)
                if log.isEnabledFor(10):
                    traceback.print_exc(file=sys.stderr)
        return _StubPoseEngine(POSE_COMPLEXITY[tier])

    def _make_asr(self, tier: str) -> Any:
        if not self.prefer_stub:
            try:
                from common.engines.asr_engine import AsrEngine
                m = self._models
                d = m["paraformer_dir"] if tier == "paraformer-large-int8" else m["zipformer_dir"]
                threads = (m["paraformer_threads"] if tier == "paraformer-large-int8"
                           else m["zipformer_threads"])
                return AsrEngine(tier, resolve_repo_path(d), num_threads=threads)
            except Exception as e:  # noqa: BLE001
                _stub_warn(f"asr[{tier}]", e)
        from common.backends.stub import SyntheticASRBackend
        return SyntheticASRBackend()

    def _make_score(self, tier: str) -> Any:
        if not self.prefer_stub:
            try:
                from common.engines.score_engine import RubricStore, LayaScorer, RuleBackend
                rdir = resolve_repo_path(self._models["rubrics_dir"])
                if rdir.is_dir() and self.rubrics is None:
                    self.rubrics = RubricStore(rdir)
                if tier == "rubric":
                    return RuleBackend()
                return LayaScorer(self.rubrics, model_dir=resolve_repo_path(self._models["laya_dir"]))
            except Exception as e:  # noqa: BLE001
                _stub_warn(f"score[{tier}]", e)
        from common.backends.stub import SyntheticScoreBackend
        return SyntheticScoreBackend()

    def ensure_score(self, tier: ScoreTier) -> Any:
        """懒加载（preload_laya=False 时首次用到再建）。线程安全。"""
        with self._lock:
            if tier not in self.score:
                self.score[tier] = self._make_score(tier)
            return self.score[tier]

    def ensure_pose(self, tier: PoseTier) -> Any:
        with self._lock:
            if tier not in self.pose:
                self.pose[tier] = self._make_pose(tier)
                self.pose_warm_ms[tier] = 0.0
            return self.pose[tier]

    def ensure_asr(self, tier: AsrTier) -> Any:
        """懒加载未预热档统一走此入口拿锁（裸调 _make_asr 无锁写 dict 有竞态）。线程安全。"""
        with self._lock:
            if tier not in self.asr:
                self.asr[tier] = self._make_asr(tier)
                self.asr_warm_ms[tier] = 0.0
            return self.asr[tier]

    # ------------------------------------------------------------------ 状态

    def warm_status(self) -> dict[str, bool]:
        return {
            "pose": bool(self.pose),
            "asr": bool(self.asr),
            "score": True,  # rubric 恒可懒建
        }
