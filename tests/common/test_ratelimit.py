"""T7 验收：白名单断言全部正负例 + 令牌桶速率语义（FakeClock 零真实 sleep）+ 闸门/整形器。"""

from __future__ import annotations

import asyncio

import pytest

from common.ratelimit import (
    EXEMPT_PORTS,
    RatelimitPolicyError,
    TokenBucket,
    WeakNetShaper,
    assert_exempt,
    assert_media_only,
)
from tests.conftest import FakeClock


# ---- policy 白名单铁律 ----

def test_media_only_accepts_9000() -> None:
    assert_media_only(9000)


def test_media_only_rejects_everything_else() -> None:
    for port in (8000, 8800, 9300, 9301, 80, 443, 0, -1):
        with pytest.raises(RatelimitPolicyError):
            assert_media_only(port)


def test_exempt_whitelist() -> None:
    assert EXEMPT_PORTS == frozenset({8000, 8800, 9300, 9301})
    for port in (8000, 8800, 9300, 9301):
        assert_exempt(port)
    for port in (9000, 9001, 80):
        with pytest.raises(RatelimitPolicyError):
            assert_exempt(port)


# ---- TokenBucket（D7 签名 + clock 注入缝） ----

def test_burst_grant_then_wait() -> None:
    clock = FakeClock()
    bucket = TokenBucket(1e6, burst_bytes=65_536, clock=clock)  # 1Mbps
    assert bucket.capacity_bytes == 65_536
    assert bucket.acquire_wait(65_536) == 0.0  # 突发全额
    assert bucket.acquire_wait(1) > 0  # 桶空需等待，不扣减
    assert bucket.refill_now() == 0.0


def test_rate_semantics_125kb_per_second() -> None:
    clock = FakeClock()
    bucket = TokenBucket(1e6, burst_bytes=131_072, clock=clock)
    assert bucket.acquire_wait(131_072) == 0.0  # 清空突发
    wait = bucket.acquire_wait(125_000)  # 1Mbps → 125KB/s
    assert wait == pytest.approx(1.0, abs=1e-9)  # 桶空需等待 ≈1s
    assert bucket.refill_now() == 0.0  # 未等待不补充
    clock.advance(0.5)
    assert bucket.refill_now() == pytest.approx(62_500.0, abs=1.0)  # 惰性补充 0.5s
    assert bucket.acquire_wait(62_500) == 0.0


def test_pending_s_pure_query() -> None:
    clock = FakeClock()
    bucket = TokenBucket(1e6, burst_bytes=10_000, clock=clock)
    assert bucket.pending_s(10_000) == 0.0
    bucket.acquire_wait(10_000)
    before = bucket.refill_now()
    assert bucket.pending_s(125_000) == pytest.approx(1.0, abs=1e-9)
    assert bucket.refill_now() == before  # 查询不改状态（clock 未走亦不补）


def test_set_rate_halves_pending() -> None:
    clock = FakeClock()
    bucket = TokenBucket(1e6, burst_bytes=131_072, clock=clock)
    bucket.acquire_wait(131_072)
    assert bucket.pending_s(125_000) == pytest.approx(1.0, abs=1e-9)
    bucket.set_rate(2e6)
    assert bucket.rate_bps == pytest.approx(2e6)
    assert bucket.pending_s(125_000) == pytest.approx(0.5, abs=1e-9)  # 新速率折半


def test_set_rate_clamps_tokens_no_zeroing() -> None:
    clock = FakeClock()
    bucket = TokenBucket(2e6, burst_bytes=100_000, clock=clock)
    bucket.set_rate(1e6, burst_bytes=1_000)  # 缩容：token clamp 不清零
    assert bucket.refill_now() <= 1_000


def test_zero_rate_blocks() -> None:
    clock = FakeClock()
    bucket = TokenBucket(0, burst_bytes=100, clock=clock)
    bucket.acquire_wait(100)
    assert bucket.acquire_wait(1) == float("inf")
    assert bucket.pending_s(1) == float("inf")


def test_default_burst_50ms() -> None:
    bucket = TokenBucket(8e6, clock=FakeClock())  # 50ms 突发 = 8e6/8*0.05 = 50KB
    assert bucket.capacity_bytes == pytest.approx(50_000.0)


# ---- 事件循环直跑（WeakNetShaper 异步 send；RateLimiter 用例随类删除，§6 登记） ----

def _run(coro):
    return asyncio.run(coro)


# ---- WeakNetShaper（D7：set_profile/clear/send/stats + 积压记账） ----

def _shaper(random_value: float = 0.99) -> tuple[WeakNetShaper, list[float], FakeClock]:
    sleeps: list[float] = []
    clock = FakeClock()

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)
        clock.advance(s)

    async def fake_send(data: bytes) -> None:
        pass

    shaper = WeakNetShaper(sleep=fake_sleep, clock=clock, random_fn=lambda: random_value)
    return shaper, sleeps, clock  # type: ignore[return-value]


def test_shaper_loss_drops_and_counts() -> None:
    shaper, sleeps, _ = _shaper(random_value=0.0)  # 恒丢（0 < loss_pct）

    async def fake_send(data: bytes) -> None:
        raise AssertionError("dropped packet must not reach ws_send")

    shaper.set_profile(loss_pct=50.0)
    _run(shaper.send(fake_send, b"x" * 100))
    _run(shaper.send(fake_send, b"y" * 200))
    stats = shaper.stats()
    assert stats["dropped_msgs"] == 2
    assert stats["dropped_bytes"] == 300
    assert stats["sent_bytes"] == 0
    assert sleeps == []  # 丢包在限速/延迟之前判定


def test_shaper_latency_and_jitter_injected() -> None:
    shaper, sleeps, _ = _shaper(random_value=0.5)  # jitter 恒 0

    async def fake_send(data: bytes) -> None:
        pass

    shaper.set_profile(latency_ms=40.0, jitter_ms=15.0)
    _run(shaper.send(fake_send, b"z" * 10))
    assert sleeps == [pytest.approx(0.040, abs=1e-9)]
    assert shaper.stats()["sent_bytes"] == 10


def test_shaper_rate_limits_via_bucket() -> None:
    shaper, sleeps, _ = _shaper()

    async def fake_send(data: bytes) -> None:
        pass

    shaper.set_profile(rate_mbps=1.0)  # burst 缺省 1500B
    payload = b"a" * 45_600  # 45.6KB 帧 ≈ 352ms@1Mbps
    _run(shaper.send(fake_send, payload))
    total = sum(sleeps)
    assert 0.3 <= total <= 0.42
    assert shaper.stats()["sent_bytes"] == 45_600


def test_shaper_zero_rate_clears_like_none() -> None:
    """B2-01③ 0 语义归一：set_profile(0)=清除限速（与执行器 rate<=0→clear 同一口径），
    None 同义；旧 RateLimiter 的 0=完全阻断语义已随类删除（D7 修订）。"""
    shaper, sleeps, _ = _shaper()

    async def fake_send(data: bytes) -> None:
        pass

    shaper.set_profile(rate_mbps=1.0)
    shaper.set_profile(rate_mbps=0.0)  # 0 → 清桶直通（阻断语义不存在）
    _run(shaper.send(fake_send, b"x" * 500_000))
    assert sleeps == []  # 0=清除：不限速不阻断
    shaper.set_profile(rate_mbps=1.0)
    shaper.set_profile(rate_mbps=None)  # None 同义
    _run(shaper.send(fake_send, b"y" * 500_000))
    assert sleeps == []


def test_shaper_set_profile_reuses_bucket_no_burst_refill() -> None:
    """B2-01④/P2-9：同档重复刷新（TTL 续期场景）走 bucket.set_rate——突发不回满；
    修复前每次 set_profile 新建桶，周期性回满突发（连续限速突跳）。"""
    shaper, sleeps, _ = _shaper()

    async def fake_send(data: bytes) -> None:
        pass

    shaper.set_profile(rate_mbps=1.0)  # burst 缺省 max(1500, 6250B) = 6250B
    _run(shaper.send(fake_send, b"a" * 6250))  # 突发一次性清空
    assert sleeps == []
    shaper.set_profile(rate_mbps=1.0)  # 同档刷新：set_rate 复用桶，令牌不回满
    _run(shaper.send(fake_send, b"b" * 100))
    assert len(sleeps) == 1  # 桶空需等待 ≈0.1ms：证明突发未被刷新回满


def test_shaper_clear_restores_passthrough() -> None:
    shaper, sleeps, _ = _shaper(random_value=0.0)

    async def fake_send(data: bytes) -> None:
        pass

    shaper.set_profile(rate_mbps=1.0, latency_ms=100.0, loss_pct=100.0)
    shaper.clear()
    _run(shaper.send(fake_send, b"data"))
    assert sleeps == []
    assert shaper.stats()["sent_bytes"] == 4  # clear 后不丢不限不延



def test_shaper_backlog_ledger() -> None:
    shaper, _, _ = _shaper()
    shaper.note_enqueued(100)
    shaper.note_enqueued(50)
    assert shaper.backlog_bytes == 150
    assert shaper.backlog_items == 2
    shaper.note_flushed(100)
    shaper.note_flushed(50)  # 逐条写出
    assert (shaper.backlog_bytes, shaper.backlog_items) == (0, 0)
    with pytest.raises(ValueError):
        shaper.note_flushed(-1)
    assert "backlog_bytes" in shaper.stats()
