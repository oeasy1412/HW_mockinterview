"""E1.3 profile_laya.py —— laya/rule 单句耗时（L/R，04 计划 §3）。

要点（smoke/laya 坑 #5）：Router(models={"multilingual": 本地路径}) 显式重定向，
杜绝英文检查点懒加载 421M hub 流量；preload 前后计时 → score.load_ms；
首次 predict（含惰性初始化 ~575ms）丢弃不计；每模式 ×repeat 计时，
输出 JSON 哈希校验确定性（smoke：10 次完全一致）。

用法：
  ...\\python.exe experiments\\profiles\\profile_laya.py --side client --repeat 10 ^
      --out experiments\\results\\<run_id>

依赖 laya==0.4.2（含 torch CPU）；模型缺文件 → 退出码 2（补救 scripts\\sync_models.py）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from profile_common import (  # noqa: E402
    REPO_ROOT, add_result, die, host_info, make_run_id, now_iso_utc, write_profile,
)

DEFAULT_QUESTIONS = REPO_ROOT / "experiments" / "assets" / "questions" / "governance.json"
DEFAULT_MODELS_DIR = REPO_ROOT / "models" / "laya_multilingual" / "laya"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="laya 评分引擎 profiling（L/R）")
    ap.add_argument("--side", choices=("client", "server"), required=True)
    ap.add_argument("--mode", nargs="+", default=["single", "triple"],
                    choices=("single", "triple"))
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--with-rule", action=argparse.BooleanOptionalAction, default=True,
                    help="规则采分点引擎微基准（恒本地）")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def load_questions(path: Path) -> tuple[str, dict]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        die(f"题目文件读取失败 {path}: {e}", code=2)
    qs = doc.get("questions")
    state = doc.get("state", "")
    if not qs or not state:
        die(f"{path} 需含 state 与 questions", code=2)
    return state, qs


def rule_bench(qs: dict, n_iter: int = 1000) -> list[float]:
    """规则采分点微基准：choice 题关键词逐一字符串匹配，纯 Python µs 中位。"""
    keywords: list[str] = []
    for q in qs.values():
        crit = q.get("criteria")
        if isinstance(crit, dict):
            keywords.extend(crit.keys())
    state = "党建引领带动基层治理，党员下沉社区，统筹各方资源。" * 3
    samples_us = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        hits = [k for k in keywords if k in state]
        _ = sum(len(h) for h in hits)
        samples_us.append((time.perf_counter() - t0) * 1e6)
    return samples_us


def main() -> None:
    args = parse_args()
    try:
        from laya import Router
    except ImportError as e:
        die(f"laya 未安装（{e}）；需要 laya==0.4.2", code=2)

    models_dir = Path(args.models_dir)
    if not (models_dir / "model.safetensors").is_file():
        die(f"缺模型权重 {models_dir / 'model.safetensors'}"
            f"（补救：python scripts\\sync_models.py --src <smoke目录>）", code=2)
    state, questions = load_questions(Path(args.questions))

    results: list[dict] = []
    params = {"repeat": args.repeat, "mode": args.mode, "models_dir": str(models_dir)}

    router = Router(models={"multilingual": str(models_dir)})
    t0 = time.perf_counter()
    router.preload(["multilingual"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    add_result(results, "score.load_ms", [load_ms], "ms")
    print(f"[laya] 冷加载 {load_ms / 1000:.2f}s")

    single_q = {k: v for k, v in questions.items() if v.get("type") == "choice"} or questions
    first = True
    hashes: dict[str, set] = {"single": set(), "triple": set()}
    route_reason = ""
    for mode in args.mode:
        qs = single_q if mode == "single" else questions
        samples_ms = []
        for r in range(args.repeat + (1 if first else 0)):
            t1 = time.perf_counter()
            result = router.predict(state, qs, max_len=1024)
            dt_ms = (time.perf_counter() - t1) * 1000.0
            if first and r == 0:
                # 首次 predict 含惰性初始化，丢弃不计（smoke 实测 ~575ms）
                first = False
                try:  # 路由信息独立查询（predict 结果不带；smoke 口径 router.route()）
                    route_reason = str(getattr(router.route(state), "reason", ""))
                except Exception:
                    route_reason = ""
                continue
            samples_ms.append(dt_ms)
            hashes[mode].add(hashlib.sha256(
                json.dumps(result, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest())
        key = f"score.laya_ms.{mode}"
        row = add_result(results, key, samples_ms, "ms")
        determinism = "deterministic" if len(hashes[mode]) == 1 else f"{len(hashes[mode])} distinct"
        print(f"[laya] {key}: p50={row['p50']}ms ({determinism}, n={len(samples_ms)})")

    if args.with_rule:
        row = add_result(results, "score.rule_us", rule_bench(questions), "us")
        print(f"[laya] score.rule_us p50={row['p50']}")

    han_ok = "han" in route_reason
    print(f"[laya] route.reason 含 'han'（中文正确路由 multilingual）: {han_ok}")

    run_id = make_run_id("profile")
    path = write_profile(args.out, "laya", {
        "run_id": run_id, "side": args.side, "ts_utc": now_iso_utc(),
        "host": host_info(),
        "params": {**params, "route_reason": route_reason, "route_han_ok": han_ok},
        "results": results,
    })
    print(f"[laya] profile → {path}")


if __name__ == "__main__":
    main()
