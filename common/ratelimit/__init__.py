"""common.ratelimit — 端口白名单铁律 + 令牌桶 + 弱网整形参考实现。

生产整形单点 = client.app._LinkShaper（B2-01②）；RateLimiter 死类已删
（D7 修订，08 附录 E1）。
"""

from .bucket import TokenBucket
from .gate import WeakNetShaper
from .policy import (
    CLIENT_UI_PORT,
    CONSOLE_PORT,
    CONTROL_PORT,
    EXEMPT_PORTS,
    MEDIA_DATA_PORT,
    TELEMETRY_PORT,
    RatelimitPolicyError,
    assert_exempt,
    assert_media_only,
)

__all__ = [
    "MEDIA_DATA_PORT", "CONSOLE_PORT", "CLIENT_UI_PORT", "CONTROL_PORT", "TELEMETRY_PORT",
    "EXEMPT_PORTS", "RatelimitPolicyError", "assert_media_only", "assert_exempt",
    "TokenBucket", "WeakNetShaper",
]
