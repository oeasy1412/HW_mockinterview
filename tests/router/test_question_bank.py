"""题库轮换（QuestionBank）单测：顺序 / 排除 default / 环形轮换 / 缺文件兜底。"""

import json
from pathlib import Path

from client.router.question_bank import QuestionBank


def _write_bank(tmp_path, entries) -> str:
    p = tmp_path / "rubrics.json"
    p.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    return str(p)


def test_order_preserved_and_default_excluded(tmp_path) -> None:
    p = _write_bank(tmp_path, [
        {"rubric_id": "q1", "text": "题一"},
        {"rubric_id": "default", "text": "通用"},
        {"rubric_id": "q2", "text": "题二"},
    ])
    bank = QuestionBank(p)
    assert bank.total == 2
    assert bank.rubric_id() == "q1"
    assert bank.current()["text"] == "题一"


def test_advance_wraps_around(tmp_path) -> None:
    p = _write_bank(tmp_path, [
        {"rubric_id": "q1", "text": "题一"},
        {"rubric_id": "q2", "text": "题二"},
    ])
    bank = QuestionBank(p)
    assert bank.advance()["rubric_id"] == "q2"
    assert bank.index == 2
    assert bank.advance()["rubric_id"] == "q1"  # 环形回到第一题
    assert bank.index == 1


def test_missing_file_falls_back_to_single_default(tmp_path) -> None:
    bank = QuestionBank(str(tmp_path / "nope.json"))
    assert bank.total == 1
    assert bank.rubric_id() == "default"
    assert bank.advance()["rubric_id"] == "default"  # 环形轮换不崩


def test_corrupt_json_falls_back_to_single_default(tmp_path) -> None:
    p = tmp_path / "broken.json"
    p.write_text("{ 不是 JSON", encoding="utf-8")
    bank = QuestionBank(str(p))
    assert bank.total == 1
    assert bank.rubric_id() == "default"


def test_only_default_entries_falls_back(tmp_path) -> None:
    p = _write_bank(tmp_path, [{"rubric_id": "default", "text": "通用"}])
    bank = QuestionBank(p)
    assert bank.total == 1 and bank.rubric_id() == "default"


def test_hot_reload_picks_up_file_changes(tmp_path) -> None:
    """改 JSON 保存即生效：新题入列、题干更新、当前题按 rubric_id 对位保留。"""
    p = _write_bank(tmp_path, [
        {"rubric_id": "q1", "text": "题一旧版"},
        {"rubric_id": "q2", "text": "题二"},
    ])
    bank = QuestionBank(p)
    bank.advance()  # 当前 = q2
    _write_bank(tmp_path, [
        {"rubric_id": "q1", "text": "题一新版"},
        {"rubric_id": "q2", "text": "题二新版"},
        {"rubric_id": "q3", "text": "题三"},
    ])
    assert bank.rubric_id() == "q2"  # 当前题对位保留
    assert bank.current()["text"] == "题二新版"
    assert bank.total == 3
    assert bank.advance()["rubric_id"] == "q3"


def test_hot_reload_removed_current_falls_back_to_first(tmp_path) -> None:
    p = _write_bank(tmp_path, [
        {"rubric_id": "q1", "text": "题一"},
        {"rubric_id": "q2", "text": "题二"},
    ])
    bank = QuestionBank(p)
    bank.advance()  # 当前 = q2
    _write_bank(tmp_path, [{"rubric_id": "q9", "text": "新题"}])
    assert bank.rubric_id() == "q9"  # q2 被删 → 回首题


def test_hot_reload_corrupt_file_keeps_old_bank(tmp_path) -> None:
    p = _write_bank(tmp_path, [{"rubric_id": "q1", "text": "题一"}])
    bank = QuestionBank(p)
    Path(p).write_text("{ 半截写入", encoding="utf-8")  # 损坏：沿用旧题库不崩
    assert bank.rubric_id() == "q1" and bank.current()["text"] == "题一"
