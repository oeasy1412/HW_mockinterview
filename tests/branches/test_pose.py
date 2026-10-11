"""DP-W1 姿态支路验收：真实 mediapipe 推理 + 路由原语（EMA/交叉淡入/规则动作）。

真实模型段（mediapipe c0/c1/c2）不硬编码模型行为：无人帧接受 None 或合法 Keypoints
两种结果；确定性取"同输入序列 → 同输出序列"（跨实例逐位一致）——跟踪态内部时序
平滑使单实例对相同帧有微小漂移，逐位固定点不存在，这是 mediapipe 语义而非缺陷。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from client.backends_local.pose_local import LocalPoseBackend
from client.router.action_rules import (
    DEFAULT_CFG,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_SHOULDER,
    R_WRIST,
    ActionRules,
)
from client.router.pose_smoothing import CrossfadeBuffer, EmaSmoother
from common.backends.base import PoseBackend
from common.backends.types import Frame, Keypoints, validate_keypoints
from common.codec.jpeg import encode_jpeg
from common.engines import PoseEngine
from common.engines.pose_engine import VALID_COMPLEXITY
from common.util.config import resolve_repo_path

PERSON_JPG = resolve_repo_path("models/pose/person.jpg")
NOISE_SEED = 42  # 固定种子：纯噪声帧测试确定性


# ---------------------------------------------------------------- fixtures/helpers

def _mk_frame(jpeg: bytes, seq: int, ts_ms: float, width: int, height: int) -> Frame:
    return Frame(ts_ms=ts_ms, frame_seq=seq, jpeg=jpeg, width=width, height=height)


def _uniform_pts(value: float) -> np.ndarray:
    p = np.full((33, 4), value, dtype=np.float32)
    p[:, 3] = value  # visibility 同值，仍落在 [0,1]
    return p


def _pose_pts(
    *,
    nose: tuple[float, float] = (0.50, 0.30),
    l_shoulder: tuple[float, float] = (0.40, 0.50),
    r_shoulder: tuple[float, float] = (0.60, 0.50),
    l_wrist: tuple[float, float] = (0.15, 0.85),
    r_wrist: tuple[float, float] = (0.85, 0.85),
) -> np.ndarray:
    """合成关键点：默认"端正坐姿"（三条规则全不触发）。"""
    p = np.zeros((33, 4), dtype=np.float32)
    p[NOSE] = (*nose, 0.5, 1.0)
    p[L_SHOULDER] = (*l_shoulder, 0.5, 1.0)
    p[R_SHOULDER] = (*r_shoulder, 0.5, 1.0)
    p[L_WRIST] = (*l_wrist, 0.5, 1.0)
    p[R_WRIST] = (*r_wrist, 0.5, 1.0)
    return p


@pytest.fixture(scope="module")
def person_bgr() -> np.ndarray:
    bgr = cv2.imread(str(PERSON_JPG))
    assert bgr is not None, f"missing real-model asset: {PERSON_JPG}"
    return bgr


@pytest.fixture(scope="module")
def person_jpeg(person_bgr) -> tuple[bytes, int, int]:
    h, w = person_bgr.shape[:2]
    return encode_jpeg(person_bgr, 70), w, h


@pytest.fixture(scope="module")
def backend() -> LocalPoseBackend:
    be = LocalPoseBackend("c1")
    be.warmup()
    yield be
    be.close()


# ---------------------------------------------------------------- 真实模型：LocalPoseBackend

def test_backend_protocol_and_tier_parsing():
    be = LocalPoseBackend(0)
    try:
        assert isinstance(be, PoseBackend)  # runtime_checkable 结构检查
        assert be.tier == "c0"
    finally:
        be.close()
    for complexity, tier in ((1, "c1"), ("c2", "c2")):
        be = LocalPoseBackend(complexity)
        try:
            assert be.tier == tier
        finally:
            be.close()
    with pytest.raises(ValueError):
        LocalPoseBackend("c9")
    with pytest.raises(ValueError):
        LocalPoseBackend(3)


def test_real_person_estimate_contract(backend, person_jpeg):
    jpeg, w, h = person_jpeg
    k = backend.estimate(_mk_frame(jpeg, seq=7, ts_ms=1.0, width=w, height=h))
    assert isinstance(k, Keypoints)
    validate_keypoints(k.pts)  # shape (33,4) / f32 / x,y,visibility ∈ [0,1]
    assert k.pts.dtype == np.float32
    assert k.frame_seq == 7
    assert k.ts_ms == 1.0
    assert np.isfinite(k.pts).all()
    assert backend.last_infer_ms > 0.0


def test_real_person_tracking_determinism(person_bgr):
    """连续 3 帧跟踪态：同输入序列 → 同输出序列（两个全新实例逐位一致）。"""
    engines = [PoseEngine(1), PoseEngine(1)]
    try:
        runs = []
        for eng in engines:
            outs = [eng.estimate_bgr(person_bgr)[0] for _ in range(3)]
            assert all(o is not None for o in outs)
            runs.append(outs)
        for a, b in zip(runs[0], runs[1]):
            assert np.array_equal(a, b)
    finally:
        for eng in engines:
            eng.close()


def test_noise_frame_none_or_valid(backend):
    """纯噪声帧：None 或合法 Keypoints 都算过（不硬编码 mediapipe 行为）。"""
    rng = np.random.default_rng(NOISE_SEED)
    noise = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    jpeg = encode_jpeg(noise, 70)
    for seq in range(3):
        k = backend.estimate(_mk_frame(jpeg, seq=seq, ts_ms=float(seq), width=640, height=480))
        if k is None:
            continue
        validate_keypoints(k.pts)
        assert k.frame_seq == seq


def test_pose_engine_retier_and_close(person_bgr):
    eng = PoseEngine(0)
    try:
        eng.retier(1)
        assert eng.complexity == 1
        pts, _ = eng.estimate_bgr(person_bgr)
        assert pts is not None
        with pytest.raises(ValueError):
            eng.retier(5)
    finally:
        eng.close()
    eng.close()  # 幂等
    with pytest.raises(RuntimeError):
        eng.estimate_bgr(person_bgr)


def test_tier_infer_ms_budget(person_bgr):
    """c0/c1/c2 推理时延实测（预算 ≈19/24/68ms）；只设回归粗上限，数值进报告。"""
    eng = PoseEngine(0)
    try:
        p50_by_tier: dict[str, float] = {}
        for c in VALID_COMPLEXITY:
            if eng.complexity != c:
                eng.retier(c)
            assert eng.complexity == c
            eng.warmup()
            samples = sorted(eng.estimate_bgr(person_bgr)[1] for _ in range(15))
            p50_by_tier[f"c{c}"] = samples[len(samples) // 2]
        line = " ".join(f"{t}={v:.1f}ms" for t, v in p50_by_tier.items())
        print(f"\n[infer_ms p50 real-person 810x1080] {line} (budget ≈19/24/68ms)")
        assert all(v < 500.0 for v in p50_by_tier.values())
    finally:
        eng.close()


# ---------------------------------------------------------------- EmaSmoother

def test_ema_first_frame_passthrough():
    s = EmaSmoother(alpha=0.35)
    assert s.state is None
    k = _uniform_pts(0.5)
    out = s.update(k)
    assert np.array_equal(out, k)  # 首帧直通不爬坡
    out[0, 0] = 9.0  # 返回值/状态与调用方缓冲独立
    assert s.state[0, 0] == pytest.approx(0.5)


def test_ema_convergence_variance_below_threshold():
    s = EmaSmoother(alpha=0.35)
    lo, hi = _uniform_pts(0.45), _uniform_pts(0.55)
    history = []
    for i in range(100):
        history.append(s.update(lo if i % 2 == 0 else hi).copy())
    tail = np.stack(history[-10:])  # 收敛后
    assert float(tail.var(axis=0).max()) < 0.01
    tail_after_constant = [s.update(_uniform_pts(0.5)).copy() for _ in range(100)]
    assert np.allclose(tail_after_constant[-1], 0.5, atol=1e-6)


def test_ema_state_bytes_roundtrip():
    s = EmaSmoother(alpha=0.35)
    for i in range(5):
        s.update(_uniform_pts(0.1 * (i + 1)))
    blob = s.state_bytes()
    assert len(blob) == 528
    r = EmaSmoother.from_bytes(blob, alpha=0.35)
    assert r.alpha == 0.35
    assert np.array_equal(r.state, s.state)
    assert r.state_bytes() == blob  # 逐位往返
    with pytest.raises(ValueError):
        EmaSmoother.from_bytes(blob[:-1], alpha=0.35)
    with pytest.raises(ValueError):
        EmaSmoother(alpha=0.0)
    empty = EmaSmoother()
    with pytest.raises(RuntimeError):
        empty.state_bytes()
    empty.reset()
    assert empty.state is None


# ---------------------------------------------------------------- CrossfadeBuffer

def test_crossfade_blend_weight_monotonic():
    buf = CrossfadeBuffer(window_ms=300.0, pair_tol_ms=40.0)
    old_k, new_k = _uniform_pts(0.0), _uniform_pts(1.0)
    means: list[float] = []
    for i, ts in enumerate(range(0, 300, 50)):
        buf.push("old", old_k, float(ts), seq=2 * i + 1)
        blended = buf.push("new", new_k, float(ts), seq=2 * i + 2)
        assert blended is not None
        means.append(float(blended[:, 0].mean()))
    assert means[0] == pytest.approx(0.0)  # 窗口起点 w=0 → 纯 old
    assert means[-1] == pytest.approx(250.0 / 300.0)
    assert all(b >= a for a, b in zip(means, means[1:]))  # new 权重单调 0→1
    assert all(0.0 <= m <= 1.0 for m in means)


def test_crossfade_window_close_single_source():
    buf = CrossfadeBuffer(window_ms=300.0, pair_tol_ms=40.0)
    old_k, new_k = _uniform_pts(0.0), _uniform_pts(1.0)
    for i, ts in enumerate(range(0, 300, 100)):
        buf.push("old", old_k, float(ts), seq=2 * i + 1)
        buf.push("new", new_k, float(ts), seq=2 * i + 2)
    assert buf.push("old", old_k, 300.0, seq=99) is None  # 窗口满 → old 丢弃
    assert np.array_equal(buf.push("new", new_k, 300.0, seq=100), new_k)
    assert buf.push("old", old_k, 310.0, seq=101) is None
    assert np.array_equal(buf.push("new", new_k, 310.0, seq=102), new_k)  # 收敛单源直达


def test_crossfade_stale_seq_dropped():
    buf = CrossfadeBuffer(window_ms=300.0, pair_tol_ms=40.0)
    k = _uniform_pts(0.5)
    assert buf.push("old", k, 0.0, seq=10) is not None
    assert buf.push("new", k, 5.0, seq=11) is not None
    assert buf.push("new", k, 10.0, seq=20) is not None  # last_rendered_seq=20
    assert buf.push("old", k, 12.0, seq=15) is None  # 15 < 20-2 → 迟到帧丢弃
    assert buf.push("old", k, 14.0, seq=18) is not None  # == last-2 边界放行
    assert buf.push("old", k, 16.0, seq=17) is None
    with pytest.raises(ValueError):
        buf.push("sideways", k, 20.0, seq=30)


# ---------------------------------------------------------------- ActionRules

def test_action_rules_baseline_no_trigger():
    rules = ActionRules()
    good = _pose_pts()
    for i in range(21):
        assert rules.evaluate(good, ts_ms=100.0 * i) == []
    with pytest.raises(ValueError):
        rules.evaluate(good[:32], ts_ms=0.0)  # 契约外 shape 直接拒绝


def test_action_rules_three_rules_fire_once_in_sequence():
    rules = ActionRules()
    good = _pose_pts()
    head_down = _pose_pts(nose=(0.50, 0.72))  # 0.72 > 0.50 + 0.18
    hand_face = _pose_pts(r_wrist=(0.50, 0.35))  # 腕入 nose±0.12 包围盒
    side_turn = _pose_pts(l_shoulder=(0.20, 0.50), r_shoulder=(0.40, 0.50))  # 肩中 x=0.30
    script: list[tuple[np.ndarray, int]] = []
    script += [(good, ts) for ts in range(0, 1001, 200)]
    script += [(head_down, ts) for ts in range(1200, 2401, 200)]
    script += [(good, ts) for ts in range(2600, 3601, 200)]
    script += [(hand_face, ts) for ts in range(3800, 5401, 200)]
    script += [(good, ts) for ts in range(5600, 6601, 200)]
    script += [(side_turn, ts) for ts in range(6800, 9201, 200)]
    script += [(good, 9400)]
    events = [e for pts, ts in script for e in rules.evaluate(pts, float(ts))]
    assert [(e.code, e.ts_ms) for e in events] == [
        ("head_down", 2200.0),
        ("hand_face", 5000.0),
        ("side_turn", 8800.0),
    ]
    assert events[0].text == DEFAULT_CFG["head_down"]["text"] == "请抬头目视前方"
    assert events[1].text == "避免抓挠小动作"
    assert events[2].text == "请回正坐姿"


def test_action_rules_cooldown_10s_no_repeat():
    rules = ActionRules()
    head_down = _pose_pts(nose=(0.50, 0.72))
    events = []
    for ts in range(0, 11001, 100):  # 持续低头 11s
        events += rules.evaluate(head_down, float(ts))
    assert [(e.code, e.ts_ms) for e in events] == [
        ("head_down", 1000.0),  # 持续 1.0s 触发
        ("head_down", 11000.0),  # 冷却 10s 满 + 重新持续 1.0s
    ]


def test_action_rules_continuity_break_resets_hold():
    rules = ActionRules()
    bad = _pose_pts(nose=(0.50, 0.72))
    good = _pose_pts()
    for ts in range(0, 401, 100):  # 持续 0.4s（不足 1.0s）
        assert rules.evaluate(bad, float(ts)) == []
    assert rules.evaluate(good, 500.0) == []  # 中断 → 计时重置
    for ts in range(600, 1501, 100):  # 重新累计仅 0.9s
        assert rules.evaluate(bad, float(ts)) == []
    events = rules.evaluate(bad, 1600.0)  # 连续满 1.0s（600→1600）
    assert [e.code for e in events] == ["head_down"]
    assert events[0].ts_ms == 1600.0


def test_action_rules_custom_cfg():
    rules = ActionRules({"head_down": {"hold_ms": 300.0}, "cooldown_ms": 500.0})
    bad = _pose_pts(nose=(0.50, 0.72))
    events = []
    for ts in range(0, 901, 100):
        events += rules.evaluate(bad, float(ts))
    assert [e.ts_ms for e in events] == [300.0, 800.0]  # 自定义 hold/冷却生效
