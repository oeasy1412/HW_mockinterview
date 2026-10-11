"""SubtitleAnchor 全分支单测（零回跳语义，02 计划 §6.3）。

四分支：覆盖（剥前缀）/ 回跳重复（不上屏）/ 分叉（不上屏+计数）/ 无锚直通；
另覆盖：迟到 sid 过滤、final 清锚、跨句锚失效。
"""

from __future__ import annotations

from client.router.subtitle_anchor import SubtitleAnchor


def test_no_anchor_passthrough() -> None:
    a = SubtitleAnchor()
    assert a.display(0, "你好，请自我介绍", False) == "你好，请自我介绍"
    assert a.display(0, "你好，请自我介绍。", False) == "你好，请自我介绍。"
    assert a.fork_count == 0 and a.warn_count == 0


def test_commit_records_len_and_fingerprint() -> None:
    a = SubtitleAnchor()
    a.commit("今天天气")
    assert a.anchor_len == 4
    assert a.fingerprint  # 尾部 8-gram sha256 前缀，非空


def test_cover_strips_prefix_and_consumes_anchor() -> None:
    a = SubtitleAnchor()
    a.commit("今天天")
    assert a.display(0, "今天天气很好", False) == "气很好"  # 覆盖锚 → 剥前缀，上屏增量
    assert a.display(0, "今天天气很好，", False) == "今天天气很好，"  # 锚已消费 → 直通全量


def test_regression_suppressed() -> None:
    a = SubtitleAnchor()
    a.commit("今天天气很好")
    assert a.display(0, "今天", False) is None  # 回跳
    assert a.display(0, "今天天气", False) is None  # 仍是被锚覆盖的前缀
    assert a.display(0, "今天天气很好", False) is None  # 等长重复
    assert a.display(0, "", False) is None  # 空文本属回跳分支
    assert a.fork_count == 0 and a.warn_count == 0  # 未误计分叉


def test_fork_suppressed_and_counted() -> None:
    a = SubtitleAnchor()
    a.commit("今天天")
    assert a.display(0, "明天见", False) is None
    assert a.fork_count == 1 and a.warn_count == 1
    assert a.display(0, "今天天气", False) == "气"  # 分叉后仍可被覆盖锚救回（剥锚 3 字前缀）


def test_late_sid_filtered() -> None:
    a = SubtitleAnchor()
    assert a.display(5, "当前句", False) == "当前句"
    assert a.display(4, "旧句迟到", True) is None  # sid < last_sid → 丢（final 也丢）
    assert a.fork_count == 0 and a.warn_count == 0


def test_final_clears_anchor_state() -> None:
    a = SubtitleAnchor()
    a.commit("今天天")
    assert a.display(0, "别的结果", True) is None  # 分叉 → final 不上屏
    assert a.display(0, "别的结果", False) == "别的结果"  # final 已清锚 → 直通
    assert a.display(0, "今天天气", False) == "今天天气"  # 覆盖分支不再触发


def test_new_sid_invalidates_anchor() -> None:
    a = SubtitleAnchor()
    a.commit("旧句残留")
    assert a.display(1, "新句", False) == "新句"  # 跨句锚失效 → 直通
    assert a.display(1, "新句继续", False) == "新句继续"
