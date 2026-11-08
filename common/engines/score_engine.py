"""评分引擎：RubricStore 查表 + LayaScorer（laya-322M 本地推理）+ RuleBackend 关键词兜底（离线硬化，绝不联网）。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, ItemsView, Mapping, Sequence

from common.backends.types import ScoreResult
from common.util.config import ConfigError, assert_ascii_path, repo_root

DEFAULT_RUBRIC_DIRNAME = Path("configs") / "rubrics"

RUBRIC_REQUIRED_KEYS: tuple[str, ...] = (
    "rubric_id",
    "question_id",
    "text",
    "choice_criteria",
    "score_criteria",
    "off_topic_stmt",
    "off_topic_threshold",
    "default",
)

# RuleBackend 默认关键词组（rubric_id → 采分关键词，子串匹配）
DEFAULT_RULE_GROUPS: dict[str, tuple[str, ...]] = {
    "interview-v1-strengths-weaknesses": ("优点", "缺点", "改进"),
    "teaching-v1-photosynthesis": ("光合", "原料", "产物", "能量", "氧气", "二氧化碳"),
    "service-v1-complaint-handling": ("共情", "道歉", "询问", "方案", "跟进", "换货", "退款"),
    "sales-v1-product-pitch": ("降噪", "音质", "续航", "舒适", "场景"),
}


class RubricStore:
    """rubric JSON 加载与查表；目录模式按文件名序合并（后者覆盖同 id），返回条目调用方只读。"""

    def __init__(self, path_or_dir: str | Path) -> None:
        p = Path(path_or_dir)
        if p.is_dir():
            files = sorted(p.glob("*.json"))
            if not files:
                raise ConfigError(f"no rubric *.json under {p.as_posix()}")
        else:
            files = [p]
        self._files = files
        self._dir = p if p.is_dir() else None
        self._load()

    def _load(self) -> None:
        """读取全部 rubric 文件并重建查表与 default 兜底；记录 mtime 供热重载比对。"""
        self._rubrics: dict[str, dict[str, Any]] = {}
        for f in self._files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except FileNotFoundError as e:
                raise ConfigError(f"rubric file not found: {f.as_posix()}") from e
            except json.JSONDecodeError as e:
                raise ConfigError(f"invalid JSON in {f.as_posix()}: {e}") from e
            for entry in data if isinstance(data, list) else [data]:
                self._add(entry, f)
        self._default: dict[str, Any] | None = next(
            (r for r in self._rubrics.values() if r["default"]), None
        )
        self._mtimes = {f: f.stat().st_mtime for f in self._files}

    def _reload_if_changed(self) -> None:
        """任一 rubric 文件 mtime 变化或目录新增/删除文件即整表重载；损坏文件则保留旧表不炸引擎。"""
        try:
            if self._dir is not None:
                files = sorted(self._dir.glob("*.json"))
                if files == self._files and all(
                    f.stat().st_mtime == m for f, m in self._mtimes.items()
                ):
                    return
                self._files = files  # 新增/删除文件也纳入热重载
            elif all(f.stat().st_mtime == m for f, m in self._mtimes.items()):
                return
        except OSError:
            return
        try:
            self._load()
        except (ConfigError, OSError):
            pass  # 新文件不可用：沿用上次加载的完整表，下次 mtime 再变时重试

    def _add(self, entry: Any, src: Path) -> None:
        where = src.as_posix()
        if not isinstance(entry, dict):
            raise ConfigError(f"{where}: rubric entry must be a JSON object")
        missing = [k for k in RUBRIC_REQUIRED_KEYS if k not in entry]
        if missing:
            raise ConfigError(
                f"{where}: rubric {entry.get('rubric_id', '?')!r} missing keys {missing}"
            )
        if not isinstance(entry["choice_criteria"], dict) or not entry["choice_criteria"]:
            raise ConfigError(
                f"{where}: rubric {entry['rubric_id']!r} choice_criteria must be a non-empty dict"
            )
        if not isinstance(entry["score_criteria"], list) or len(entry["score_criteria"]) != 5:
            raise ConfigError(
                f"{where}: rubric {entry['rubric_id']!r} score_criteria must list 5 levels"
            )
        threshold = entry["off_topic_threshold"]
        if not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) <= 1.0:
            raise ConfigError(
                f"{where}: rubric {entry['rubric_id']!r} off_topic_threshold must be in [0,1]"
            )
        self._rubrics[entry["rubric_id"]] = entry

    def get(self, rubric_id: str) -> dict[str, Any]:
        """按 id 取 rubric；miss 落 "default" 条目；无 default 落第一题（热重载题库可能没写兜底条目）。"""
        self._reload_if_changed()
        rubric = self._rubrics.get(rubric_id)
        if rubric is None:
            rubric = self._default
        if rubric is None and self._rubrics:
            rubric = next(iter(self._rubrics.values()))
        if rubric is None:
            raise KeyError(rubric_id)
        return rubric

    def items(self) -> ItemsView[str, dict[str, Any]]:
        """全部 (rubric_id, entry)，含 default 条目。"""
        return self._rubrics.items()


def _rule_result(answer: str, keywords: Sequence[str]) -> ScoreResult:
    """RuleBackend 同款关键词命中 → ScoreResult（确定性；choice 保持给定顺序）。"""
    choice = [k for k in keywords if k in answer]
    hits = len(choice)
    return ScoreResult(
        sentence_id=0,
        choice=choice,
        score={"对策质量": 1.0 + min(4.0, float(hits))},
        off_topic=hits == 0,
        wrong_prob=0.0,  # 规则引擎无该判定头
        confidence=min(1.0, 0.3 * hits),
        engine="rubric",
    )


class RuleBackend:
    """关键词规则评分（L3 兜底档，确定性 <1ms）：单句独立评分、不累积句缓冲（reset 防泄漏契约）。"""

    engine = "rubric"

    def __init__(self, rubric_groups: Mapping[str, Sequence[str]] | None = None) -> None:
        self._groups: dict[str, tuple[str, ...]] = (
            {k: tuple(v) for k, v in rubric_groups.items()}
            if rubric_groups is not None
            else dict(DEFAULT_RULE_GROUPS)
        )

    def warmup(self) -> None:
        """无权重可预热；接口保留（ScoreBackend 同签名）。"""
        return None

    def score(self, answer: str, rubric_id: str) -> ScoreResult:
        return _rule_result(answer, self._groups.get(rubric_id, ()))

    def reset(self) -> None:
        """无句状态可清；接口保留。"""
        return None


class LayaScorer:
    """laya-322M 多语言检查点本地评分（score 档主力）：构造期 preload 付清 ~9s 冷加载，离线强制。"""

    engine = "laya-322M"

    CHOICE_KEY = "要点"
    SCORE_KEY = "维度分"
    NOUL_KEY = "偏题"

    def __init__(self, rubrics: RubricStore, model_dir: Path | None = None) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        if model_dir is None:
            model_dir = repo_root() / "models" / "laya_multilingual" / "laya"
        self._model_dir = assert_ascii_path(Path(model_dir))
        self._rubrics = rubrics
        self.english_fallback = 0
        self._last_infer_ms = 0.0
        self.last_raw: dict[str, Any] | None = None  # 最近一次 predict 原始输出（调试/断言）
        from laya import Router  # 延迟导入：torch/transformers import ~4s，勿拖累 common.engines

        self._router = Router(models={"multilingual": str(self._model_dir)})
        self._router.preload(["multilingual"])

    @staticmethod
    def _questions(rubric: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """rubric JSON → laya QUESTIONS 三题型拼装（smoke 验证过的形状）。"""
        return {
            LayaScorer.CHOICE_KEY: {
                "type": "choice",
                "instructions": "该考生答案主要围绕哪个采分要点展开？",
                "criteria": dict(rubric["choice_criteria"]),
            },
            LayaScorer.SCORE_KEY: {
                "type": "score",
                "instructions": "综合评价该答案的对策质量（1-5分）",
                "criteria": list(rubric["score_criteria"]),
            },
            LayaScorer.NOUL_KEY: {
                "type": "noul",
                "instructions": rubric["off_topic_stmt"],
            },
        }

    def warmup(self) -> None:
        """__init__ 已 preload；幂等接口（ScoreBackend 同签名）。"""
        return None

    def score(self, answer: str, rubric_id: str) -> ScoreResult:
        rubric = self._rubrics.get(rubric_id)
        questions = self._questions(rubric)
        decision = self._router.route(answer, questions)
        if decision["model"] != "multilingual":
            # 英文等非 multilingual 路由：该检查点未本地重定向，离线下 predict 必失败 → 关键词兜底
            self.english_fallback += 1
            return _rule_result(answer, tuple(rubric["choice_criteria"]))
        t0 = time.perf_counter()
        result = self._router.predict(answer, questions, max_len=1024)  # max_len 显式
        self._last_infer_ms = (time.perf_counter() - t0) * 1000.0
        self.last_raw = result
        return self._map(result["answers"], rubric)

    def _map(self, ans: Mapping[str, Any], rubric: Mapping[str, Any]) -> ScoreResult:
        """laya answers → ScoreResult（键名以冒烟实测输出为准：choice/score/noul + probabilities）。"""
        gold = ans[self.CHOICE_KEY]
        probs: dict[str, float] = gold.get("probabilities") or {}
        label = gold.get("choice") or (max(probs, key=probs.get) if probs else None)
        choice = [label] if label else []
        confidence = float(gold.get("confidence", max(probs.values()) if probs else 0.0))
        # score 题输出 0-4 legend 期望分 → +1 映射 1-5 制（勿用 argmax：首位偏置，见冒烟备注）
        grad = ans[self.SCORE_KEY]
        expected = grad.get("score")
        if expected is None:
            gprobs: dict[str, float] = grad.get("probabilities") or {}
            expected = float(max(gprobs, key=gprobs.get)) if gprobs else 0.0
        noul = float(ans[self.NOUL_KEY].get("noul", 0.0))
        return ScoreResult(
            sentence_id=0,  # dispatcher 盖章
            choice=choice,
            score={"对策质量": float(expected) + 1.0},
            off_topic=noul > float(rubric["off_topic_threshold"]),
            wrong_prob=noul,
            confidence=confidence,
            engine=self.engine,
        )

    @property
    def last_infer_ms(self) -> float:
        """最近一次 multilingual 前向耗时（毫秒；路由兜底路径不改写）。"""
        return self._last_infer_ms

    def reset(self) -> None:
        """无句状态（单请求推理）；接口保留（ScoreBackend Protocol）。"""
        return None
