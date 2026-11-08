"""DP-W3 评分支路：RuleBackend 全分支（确定性/边界/契约对齐）+ LayaScorer 真实模型 + 工厂。

真实模型 fixture 为 module 级：冷加载 ~9-30s（视 CPU 争用）每会话一次；单题前向预算
160-200ms（smoke 基线 167.9ms@8 线程空闲机）。
"""

from __future__ import annotations

import time

import pytest

from client.backends_local.score_local import LocalScoreBackend
from common.engines.score_engine import LayaScorer, RuleBackend, RubricStore
from common.util.config import repo_root

RUBRIC_FILE = repo_root() / "configs" / "rubrics" / "civil_v1.json"

GOOD_ANSWER = (
    "我的优点是擅长数据分析，能快速把零散问题沉淀成方法论；"
    "缺点是有时过于追求细节，我通过给任务设定时间盒来改进，目前交付效率已明显提升。"
)
OFF_TOPIC_ANSWER = "今天天气真不错"
STRENGTHS_LABELS = {"优点", "缺点", "改进"}


class TestRuleBackend:
    """规则后端全分支：无模型、确定性、<5ms。"""

    def test_full_hit_boundary(self) -> None:
        be = RuleBackend()
        r = be.score(
            "我的优点是擅长数据分析；缺点是有时过于追求细节，我通过设定时间盒改进了工作方式。",
            "interview-v1-strengths-weaknesses",
        )
        assert r.choice == ["优点", "缺点", "改进"]  # 保持给定顺序
        assert r.off_topic is False
        assert r.confidence == pytest.approx(0.9)  # 3 hits × 0.3
        assert r.score == {"对策质量": 4.0}  # 1 + min(4, 3)

    def test_partial_hit(self) -> None:
        be = RuleBackend()
        r = be.score("我讲讲我的优点，以及我是怎么改进的。", "interview-v1-strengths-weaknesses")
        assert r.choice == ["优点", "改进"]
        assert r.off_topic is False
        assert r.confidence == pytest.approx(0.6)  # 2 hits × 0.3
        assert r.score == {"对策质量": 3.0}  # 1 + min(4, 2)

    def test_zero_hit_off_topic(self) -> None:
        be = RuleBackend()
        r = be.score(OFF_TOPIC_ANSWER, "q-self-intro")
        assert r.choice == []
        assert r.off_topic is True
        assert r.confidence == 0.0
        assert r.score == {"对策质量": 1.0}
        assert r.engine == "rubric"
        assert r.sentence_id == 0  # dispatcher 盖章位

    def test_deterministic_repeat(self) -> None:
        be = RuleBackend()
        a = be.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        b = be.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        assert a == b

    def test_reset_no_leak(self) -> None:
        """契约 test_reset_between_sentences 同款：reset 后旧句不得泄漏进本句判定。"""
        be = RuleBackend()
        be.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        be.reset()
        r = be.score(OFF_TOPIC_ANSWER, "interview-v1-strengths-weaknesses")
        assert r.off_topic is True  # 不累积句缓冲 → 零命中

    def test_unknown_rubric_all_miss(self) -> None:
        be = RuleBackend()
        r = be.score(GOOD_ANSWER, "no-such-rubric")
        assert r.choice == []
        assert r.off_topic is True

    def test_custom_groups(self) -> None:
        be = RuleBackend({"x": ("甲",)})
        assert be.score("甲乙丙", "x").choice == ["甲"]
        assert be.score("乙丙", "x").off_topic is True

    def test_under_5ms(self) -> None:
        be = RuleBackend()
        be.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")  # 预热路径
        t0 = time.perf_counter()
        for _ in range(20):
            be.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        per_ms = (time.perf_counter() - t0) * 1000.0 / 20
        assert per_ms < 5.0


@pytest.fixture(scope="module")
def laya() -> LayaScorer:
    """真实 322M 检查点：冷加载每 module 一次（进程启动期语义）。"""
    return LayaScorer(RubricStore(RUBRIC_FILE))


class TestLayaScorer:
    """真实推理：映射键名以冒烟/实测输出为准（要点.choice / 维度分.score / 偏题.noul）。"""

    def test_good_answer_full_mapping(self, laya: LayaScorer) -> None:
        r = laya.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        assert r.engine == "laya-322M"
        assert r.sentence_id == 0
        assert len(r.choice) == 1 and r.choice[0] in STRENGTHS_LABELS
        raw = laya.last_raw["answers"]
        # 键名固化：choice/score/noul + probabilities（映射所依赖的实测结构）
        assert "choice" in raw["要点"] and "probabilities" in raw["要点"]
        assert "score" in raw["维度分"] and "probabilities" in raw["维度分"]
        assert "noul" in raw["偏题"]
        probs = raw["要点"]["probabilities"]
        assert set(probs) == STRENGTHS_LABELS
        assert abs(sum(probs.values()) - 1.0) < 1e-2  # 概率分布和 ≈1
        assert 1.0 <= r.score["对策质量"] <= 5.0  # 期望分 0-4 → +1 映射
        assert r.off_topic is False
        assert 0.0 <= r.confidence <= 1.0

    def test_last_infer_ms_recorded(self, laya: LayaScorer) -> None:
        laya.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        assert laya.last_infer_ms > 0.0
        # smoke 基线单题 168ms；三题合一 438ms。1.5s 阈值在批末全量并发下实测假失败
        # （附录 A：3 跑 2 败 2141-2337ms；b1 批末门禁再实测 1662ms）——放宽到 3s
        # 硬上限，仅拦截"推理未记录/数量级回退"的真回归
        assert laya.last_infer_ms < 3000.0

    def test_unrelated_answer_off_topic_mapping(self, laya: LayaScorer) -> None:
        """无关答案：noul 阈值映射按公式核对。

        实测备注：322M 零样本 noul 头对本域系统性给 ~0（6 个无关候选 0.0000-0.0660），
        "今天天气真不错" noul=0.0012 → off_topic=False；偏题判定的确定性兜底由
        RuleBackend 关键词层承担（dispatcher fallback / english fallback 路径，
        见 test_dispatcher 的 test_timeout_fallback_internal_rule）。
        """
        r = laya.score(OFF_TOPIC_ANSWER, "interview-v1-strengths-weaknesses")
        noul = laya.last_raw["answers"]["偏题"]["noul"]
        thr = laya._rubrics.get("interview-v1-strengths-weaknesses")["off_topic_threshold"]
        assert r.off_topic == (noul > thr)  # 映射公式（阈值按题配置，优缺点题 0.99 屏蔽 noul 误报）
        assert 0.0 <= noul <= 1.0

    def test_english_routes_to_rule_fallback(self, laya: LayaScorer) -> None:
        before = laya.english_fallback
        r = laya.score(
            "I would highlight my strength in data analysis and share how I improved my "
            "attention-to-detail weakness with time-boxing.",
            "interview-v1-strengths-weaknesses",
        )
        assert r.engine == "rubric"  # 英文检查点未本地重定向 → 关键词兜底
        assert laya.english_fallback == before + 1
        # 英文不含中文关键词 → 零命中 → off_topic（rule 层的偏题判定生效）
        assert r.off_topic is True

    def test_unknown_rubric_falls_back_to_first_entry(self, laya: LayaScorer) -> None:
        store = RubricStore(RUBRIC_FILE)
        first = next(iter(store.items()))[1]
        assert store.get("no-such-rubric") is first  # 题库无 default 条目 → 回落第一题
        r = laya.score(GOOD_ANSWER, "no-such-rubric")
        assert r.engine == "laya-322M"
        assert len(r.choice) == 1 and r.choice[0] in STRENGTHS_LABELS
        assert 1.0 <= r.score["对策质量"] <= 5.0

    def test_reset_is_noop_interface(self, laya: LayaScorer) -> None:
        assert laya.reset() is None
        assert laya.warmup() is None  # 构造期已 preload，幂等


@pytest.fixture(scope="module")
def local_laya_backend() -> LocalScoreBackend:
    """工厂默认路径：rubrics=None → repo rubric JSON；真实加载一次。"""
    return LocalScoreBackend("laya-322M")


class TestLocalScoreBackend:
    def test_rubric_tier_fast(self) -> None:
        be = LocalScoreBackend("rubric")
        assert be.engine == "rubric"
        r = be.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        assert r.choice == ["优点", "缺点", "改进"]  # GOOD_ANSWER 含全部三个关键词 → 3 命中

    def test_invalid_tier_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown score tier"):
            LocalScoreBackend("laya-7B")

    def test_laya_tier_delegates(self, local_laya_backend: LocalScoreBackend) -> None:
        assert local_laya_backend.tier == "laya-322M"
        assert local_laya_backend.engine == "laya-322M"
        r = local_laya_backend.score(GOOD_ANSWER, "interview-v1-strengths-weaknesses")
        assert r.engine == "laya-322M"
        assert r.choice[0] in STRENGTHS_LABELS
        local_laya_backend.warmup()  # 透传幂等
