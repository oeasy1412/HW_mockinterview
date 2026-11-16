"""限速白名单铁律（架构决策记录在案）：限速/弱网注入只允许作用于数据面 9000。"""

from __future__ import annotations

MEDIA_DATA_PORT = 9000  # 唯一限速对象（锁定端口案）
# 端口角色：10300=server 托管的切分控制台；8800=client 面试者 UI（仅回环）
CONSOLE_PORT, CLIENT_UI_PORT, CONTROL_PORT, TELEMETRY_PORT = 10300, 8800, 9300, 9301
EXEMPT_PORTS = frozenset({10300, 8800, 9300, 9301})


class RatelimitPolicyError(RuntimeError):
    """违反限速挂载白名单。"""


def assert_media_only(port: int) -> None:
    """port != 9000 → RatelimitPolicyError。令牌桶/注入挂载点唯一合法目标（限速白名单铁律）。"""
    if port != MEDIA_DATA_PORT:
        raise RatelimitPolicyError(
            f"rate limiting is only allowed on media port {MEDIA_DATA_PORT}, got {port}"
        )


def assert_exempt(port: int) -> None:
    """port not in EXEMPT_PORTS → RatelimitPolicyError。check_env 白名单断言用。"""
    if port not in EXEMPT_PORTS:
        raise RatelimitPolicyError(
            f"port {port} is not in the exempt set {sorted(EXEMPT_PORTS)}"
        )
