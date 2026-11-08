"""统一日志：幂等 handler，StreamHandler 强制 UTF-8（配合 chcp 65001 防 PowerShell 5.1 乱码）。"""

from __future__ import annotations

import logging
import sys

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """统一 format，幂等（重复调用不叠加 handler）。"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(getattr(h, "_mockinterview_std", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        # sys.stderr 是 TextIOWrapper：reconfigure 强制 UTF-8 绕开控制台默认 GBK；不可 reconfigure 的流静默回退。
        try:
            handler.stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, OSError, ValueError):
            pass
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        handler._mockinterview_std = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False
    return logger
