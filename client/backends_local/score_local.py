"""本地评分后端工厂（DP-W3）：按 tier 分派 LayaScorer / RuleBackend，ScoreBackend 同签名。"""

from __future__ import annotations

from pathlib import Path

from common.backends.types import ScoreResult
from common.engines.score_engine import LayaScorer, RuleBackend, RubricStore
from common.schema.placement import SCORE_TIER
from common.util.config import repo_root

DEFAULT_RUBRIC_FILE = Path("configs") / "rubrics" / "civil_v1.json"


class LocalScoreBackend:
    """tier 分派的本地评分后端。

    - tier="laya-322M" → LayaScorer（构造期冷加载 ~9s；rubrics 缺省取 repo rubric JSON）
    - tier="rubric"    → RuleBackend（关键词，确定性）

    score/reset/warmup 透传内层引擎；sentence_id 恒 0，由 SentenceDispatcher 盖章。
    """

    def __init__(
        self,
        tier: str,
        rubrics: RubricStore | None = None,
        model_dir: Path | None = None,
    ) -> None:
        if tier not in SCORE_TIER:
            raise ValueError(f"unknown score tier: {tier!r} (expected one of {SCORE_TIER})")
        self.tier = tier
        if tier == "laya-322M":
            store = rubrics if rubrics is not None else RubricStore(repo_root() / DEFAULT_RUBRIC_FILE)
            self._impl: LayaScorer | RuleBackend = LayaScorer(store, model_dir=model_dir)
        else:
            self._impl = RuleBackend()

    @property
    def engine(self) -> str:
        return self._impl.engine

    def warmup(self) -> None:
        """透传内层引擎（LayaScorer 构造期已 preload；幂等）。"""
        self._impl.warmup()

    def score(self, answer: str, rubric_id: str) -> ScoreResult:
        return self._impl.score(answer, rubric_id)

    def reset(self) -> None:
        self._impl.reset()
