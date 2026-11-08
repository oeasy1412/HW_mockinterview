"""自动切题（TurnManager）单测：结束语直切 / 答后静音 30s / 开场礼貌语不误切 / 状态重置。"""

from client.router.turn_manager import TurnManager


def test_ending_phrase_switches_immediately() -> None:
    tm = TurnManager()
    assert tm.on_sentence("我先说一下我的看法。", 500.0) is False  # 首句正常作答
    assert tm.on_sentence("我的回答就是这些，谢谢各位考官。", 1000.0) is True


def test_ending_phrase_as_substring_still_matches() -> None:
    tm = TurnManager()
    assert tm.on_sentence("我先说一下我的看法。", 500.0) is False
    assert tm.on_sentence("以上就是我对该问题的全部看法。", 1000.0) is True


def test_normal_sentence_does_not_switch_and_sets_baseline() -> None:
    tm = TurnManager()
    assert tm.on_sentence("我觉得应该先调研再制定方案。", 1000.0) is False
    assert tm.tick(1000.0 + 29999.0) is False   # 29.9s：未满 30s
    assert tm.tick(1000.0 + 30001.0) is True    # 30s 静音满 → 切


def test_no_answer_no_silence_switch() -> None:
    """切题后没人作答：空闲不触发轮换（answered=False 保护）。"""
    tm = TurnManager()
    tm.on_advance()
    assert tm.tick(999_999.0) is False


def test_new_sentence_resets_silence_baseline() -> None:
    tm = TurnManager()
    tm.on_sentence("第一句。", 1000.0)
    tm.on_sentence("第二句。", 30_000.0)  # 新句刷新静音基线
    assert tm.tick(59_000.0) is False    # 距第二句 29s：未满
    assert tm.tick(60_001.0) is True     # 距第二句 30s → 切


def test_on_advance_clears_state() -> None:
    tm = TurnManager()
    tm.on_sentence("第一句。", 1000.0)
    tm.on_advance()
    assert tm.tick(999_999.0) is False  # 清零后空闲不切（answered=False 保护）
