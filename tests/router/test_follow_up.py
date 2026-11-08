"""追问引擎（FollowUpAdvisor）单测：一句一报 / 三档判定 / 异常值拦截 / 题库话术覆盖。"""

from client.router.follow_up import FollowUpAdvisor


def _result(choice=(), score=None, off_topic=False, conf=0.9, sid=1,
            engine="laya-322M") -> object:
    from common.backends.types import ScoreResult
    return ScoreResult(sentence_id=sid, choice=list(choice),
                       score=dict(score or {}), off_topic=off_topic,
                       confidence=conf, engine=engine)


def _rubric(criteria=("党建引领", "群众自治", "技术赋能"), **follow_ups) -> dict:
    r = {"rubric_id": "q1", "choice_criteria": {k: "判据" for k in criteria}}
    if follow_ups:
        r["follow_ups"] = follow_ups
    return r


def test_off_topic_sentence_is_bad() -> None:
    """本句偏题 → 直接 bad（逐句独立判断）。"""
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(off_topic=True, score={"内容": 5.0}), _rubric())
    assert fw is not None and fw.tier == "bad"


def test_high_avg_is_good() -> None:
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(score={"内容": 3.6}), _rubric())
    assert fw is not None and fw.tier == "good"


def test_low_avg_is_bad() -> None:
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(score={"内容": 2.0}), _rubric())
    assert fw is not None and fw.tier == "bad"


def test_mid_band_names_first_missed_criterion() -> None:
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(choice=["群众自治"], score={"内容": 3.0}), _rubric())
    assert fw is not None and fw.tier == "mid"
    assert "党建引领" in fw.text  # 未命中的第一个采分点被点名


def test_mid_band_all_hit_stays_mid_by_avg() -> None:
    """全命中但均分 3.0（中间带）→ 仍是 mid，话术用泛化提醒。"""
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(choice=["党建引领", "群众自治", "技术赋能"],
                              score={"内容": 3.0}), _rubric())
    assert fw is not None and fw.tier == "mid"
    assert fw.text == "请再展开讲讲具体的做法和思路。"


def test_mid_band_without_criteria_falls_to_generic_mid() -> None:
    """题库条目无 choice_criteria（如 default 兜底档）：中间档不误判为 good。"""
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(score={"内容": 3.0}), {"rubric_id": "q1"})
    assert fw is not None and fw.tier == "mid"
    assert fw.text == "请再展开讲讲具体的做法和思路。"


def test_rule_engine_dims_follow_score_value() -> None:
    """规则档带维度分（1+命中数）：均分语义与 laya 档一致。"""
    rubric = _rubric()
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(choice=["党建引领"], score={"对策质量": 2.0},
                              engine="rubric"), rubric)
    assert fw is not None and fw.tier == "bad"  # 期望分 2.0 < 2.5
    fw = FollowUpAdvisor().on_score(_result(choice=["党建引领", "群众自治", "技术赋能"],
                                            score={"对策质量": 4.0}, engine="rubric"), rubric)
    assert fw is not None and fw.tier == "good"  # 全命中 → 期望分 4.0


def test_low_confidence_sentence_still_pops() -> None:
    """每句必弹：低置信也是正常句，照常出卡（无冷却）。"""
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(score={"内容": 5.0}, conf=0.1), _rubric())
    assert fw is not None and fw.tier == "good"


def test_nan_confidence_sentence_ignored() -> None:
    """异常值（NaN/负置信）拦截。"""
    adv = FollowUpAdvisor()
    assert adv.on_score(_result(score={"内容": float("nan")}, conf=float("nan")), _rubric()) is None
    assert adv.on_score(_result(score={"内容": 3.0}, conf=-1.0), _rubric()) is None


def test_rubric_follow_ups_override_default_text() -> None:
    adv = FollowUpAdvisor()
    fw = adv.on_score(_result(score={"内容": 4.0}),
                      _rubric(good="很好，思路清晰。"))
    assert fw is not None and fw.text == "很好，思路清晰。"


def test_every_sentence_reports_independently() -> None:
    """一句一报：连续两句相同输入，各自独立出卡（无状态）。"""
    adv = FollowUpAdvisor()
    a = adv.on_score(_result(score={"内容": 3.0}), _rubric())
    b = adv.on_score(_result(score={"内容": 3.0}, sid=2), _rubric())
    assert a is not None and b is not None and a.tier == b.tier == "mid"
