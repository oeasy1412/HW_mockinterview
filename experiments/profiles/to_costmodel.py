"""E1.5 to_costmodel.py —— profiling 结果校验、回填成本参数、min-cut 决策 diff（04 计划 §3）。

- 读 --runs 各 profiling run 目录的 profiles/*.json，按 key+side 建索引，合并取 L/R；
- 必需键清单（profile_common.PARAM_SPECS required + L/R 侧配对）缺失 → 退出码 3；
  n < --min-n → 退出码 3；cv = std/mean > --max-cv → WARN（--strict → 退出码 4）；
- 生成 common/costmodel/params_YYYYMMDD.toml（结构与 CostParams 加载器一致：
  [meta] + [pose]/[asr]/[score] nodes/edges；溯源放 [meta.provenance]，机器可读且不破坏加载）；
- --compare：对带宽扫描表逐点用旧/新参数复算 solve_min_cut（EXT-5），输出决策翻转 diff。
  异常跳变（小幅参数变化大面积翻转）= PR 评审议题。

用法：
  ...\\python.exe experiments\\profiles\\to_costmodel.py ^
      --runs experiments\\results\\<run_server> experiments\\results\\<run_client> ^
      --out common\\costmodel\\params_test.toml --compare common\\costmodel\\params.toml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from profile_common import (  # noqa: E402
    REPO_ROOT, REQUIRED_KEYS, PARAM_SPECS, append_index, die, ensure_repo_on_path,
    make_run_id,
)

ensure_repo_on_path()

BW_SCAN_MBPS = [0.3, 0.5, 1, 2.1, 4, 6, 8, 12, 20, 100]

# 回填必需的 (参数键, side) 配对：成本模型 L/R 合成的硬依赖。
# 键以 "*" 结尾 = 前缀匹配（opus encode 键带实测 frame 档后缀，如 .f20）
REQUIRED_SIDE_KEYS: list[tuple[str, str]] = [
    *[(k, "client") for k in REQUIRED_KEYS],
    *[(k, "server") for k in REQUIRED_KEYS],
    ("asr.opus_encode_ms.b24000*", "client"),
]


def _required_present(key: str, side: str, idx: dict) -> bool:
    if key.endswith("*"):
        prefix = key[:-1]
        return any(s == side and (k == prefix or k.startswith(prefix)) for k, s in idx)
    return (key, side) in idx


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="profiling → 成本参数回填 + min-cut diff")
    ap.add_argument("--runs", nargs="+", required=True,
                    help="profiling run 目录（每台机一个），合并取 L(side=client)/R(side=server)")
    ap.add_argument("--out", default=None,
                    help="输出 TOML（缺省 common/costmodel/params_YYYYMMDD.toml）")
    ap.add_argument("--compare", default=None,
                    help="旧参数文件；提供则输出 min-cut 决策 diff")
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--max-cv", type=float, default=0.25)
    ap.add_argument("--strict", action="store_true", help="cv 超界从 WARN 升级为退出码 4")
    return ap.parse_args()


def load_index(run_dirs: list[str]) -> dict[tuple[str, str], dict]:
    """(key, side) → results 行（含 source run_id）；同键多 run 取最新 ts。"""
    idx: dict[tuple[str, str], dict] = {}
    for rd in map(Path, run_dirs):
        for pf in sorted((rd / "profiles").glob("*.json")):
            doc = json.loads(pf.read_text(encoding="utf-8"))
            side = doc.get("side", "client")
            for row in doc.get("results", []):
                k = (row["key"], side)
                prev = idx.get(k)
                if prev is None or doc.get("ts_utc", "") >= prev.get("ts_utc", ""):
                    merged = dict(row)
                    merged["ts_utc"] = doc.get("ts_utc", "")
                    merged["run_id"] = doc.get("run_id", rd.name)
                    idx[k] = merged
    return idx


def validate(idx: dict, min_n: int, max_cv: float, strict: bool) -> int:
    """返回进程退出码；缺失/样本不足 → 3，cv 超界 strict → 4。"""
    missing = sorted(f"{k} [side={s}]" for k, s in REQUIRED_SIDE_KEYS
                     if not _required_present(k, s, idx))
    code = 0
    if missing:
        print("MISSING (exit 3):", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        code = 3
    thin = [f"{k} [side={s}] n={row['n']} < {min_n}"
            for (k, s), row in sorted(idx.items())
            if row.get("n", 0) < min_n and row["key"] in PARAM_SPECS
            and not PARAM_SPECS[row["key"]].get("aggregate")]  # 聚合键（bytes/bps/load）豁免 n 检查
    if thin:
        print("INSUFFICIENT n (exit 3):", file=sys.stderr)
        for m in thin:
            print(f"  - {m}", file=sys.stderr)
        code = 3
    cv_bad = []
    for (k, s), row in sorted(idx.items()):
        mean = row.get("mean", 0.0)
        if mean > 0 and row.get("std", 0.0) / mean > max_cv:
            cv_bad.append(f"{k} [side={s}] cv={row['std'] / mean:.2f}")
    if cv_bad:
        level = "STRICT-VIOLATION (exit 4)" if strict else "WARN"
        print(f"CV > {max_cv} {level}:", file=sys.stderr)
        for m in cv_bad:
            print(f"  - {m}", file=sys.stderr)
        if strict:
            code = 4
    return code


def p50(key: str, side: str, idx: dict, *, default: float | None = None) -> float:
    row = idx.get((key, side))
    if row is None:
        if default is not None:
            return default
        raise KeyError(f"{key} [side={side}]")
    return float(row["p50"])


def find_prefix(prefix: str, side: str, idx: dict) -> tuple[str, float] | None:
    """前缀匹配参数键（opus frame 档为实测后缀）。"""
    for (k, s), row in idx.items():
        if s == side and k.startswith(prefix):
            return k, float(row["p50"])
    return None


def fmt(x: float) -> str:
    return f"{x:.4g}" if x == x else "0"


def synth_toml(idx: dict, run_ids: list[str]) -> str:
    """合成 CostParams 兼容 TOML。溯源注释逐值附；机器可读段放 [meta.provenance]
    （加载器忽略 meta 内未知键——顶层 [provenance] 会被当作支路表校验而破坏加载）。"""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    prov: dict[str, str] = {}

    def src(key: str, side: str) -> str:
        row = idx.get((key, side))
        return f"run={row['run_id']} n={row['n']} p50={row['p50']}" if row else "missing"

    def reg(name: str, key: str, side: str) -> None:
        if (key, side) in idx:
            prov[name] = f"{idx[(key, side)]['run_id']}|{side}"

    jpeg_enc_c = p50("pose.jpeg_encode_ms.640x480.q70", "client", idx)
    jpeg_enc_s = p50("pose.jpeg_encode_ms.640x480.q70", "server", idx, default=jpeg_enc_c)
    jpeg_bytes = p50("pose.jpeg_bytes.640x480.q70", "client", idx)
    opus_key_c = find_prefix("asr.opus_encode_ms.b24000.f", "client", idx)
    opus_enc_c = opus_key_c[1] if opus_key_c else p50("asr.opus_encode_ms.b24000.f20", "client", idx, default=0.2)
    opus_bps = p50("asr.opus_bps.b24000", "client", idx)
    partial_key = find_prefix("asr.partial_bps.", "server", idx)
    partial_bps = partial_key[1] if partial_key else 4000.0
    reg("pose.nodes.capture.L_ms", "pose.jpeg_encode_ms.640x480.q70", "client")
    reg("pose.nodes.capture.R_ms", "pose.jpeg_encode_ms.640x480.q70", "server")
    reg("pose.nodes.infer.L_ms", "pose.infer_ms.c1.640x480", "client")
    reg("pose.nodes.infer.R_ms", "pose.infer_ms.c1.640x480", "server")
    reg("pose.edges.capture-infer.bytes", "pose.jpeg_bytes.640x480.q70", "client")
    reg("asr.nodes.capture.L_ms", opus_key_c[0] if opus_key_c else "asr.opus_encode_ms.b24000.f20", "client")
    reg("asr.nodes.decode.L_ms", "asr.rtf.zipformer-zh-14M-int8.t2", "client")
    reg("asr.nodes.decode.R_ms", "asr.rtf.paraformer-large-int8.t2", "server")
    reg("asr.edges.capture-decode.bytes", "asr.opus_bps.b24000", "client")
    reg("score.nodes.forward.L_ms", "score.laya_ms.single", "client")
    reg("score.nodes.forward.R_ms", "score.laya_ms.single", "server")

    lines = [
        "# 成本参数回填（to_costmodel.py 自动生成；变更走 PR + source_run_id 溯源）",
        "",
        "[meta]",
        "schema_ver = 1",
        f'source_run_id = "profile-{today.replace("-", "")}"',
        f'updated = "{today}"',
        f'notes = "runs={";".join(run_ids)}；L=client R=server；回填值 p50 口径"',
        "",
        "[meta.provenance]",
    ]
    lines += [f'"{k}" = "{v}"' for k, v in sorted(prov.items())]

    lines += [
        "",
        "[pose]  # 单元 frame：强本地→采集 JPEG；movable=推理",
        'unit = "frame"',
        "[pose.nodes.capture]",
        f"L_ms = {fmt(jpeg_enc_c)}   # {src('pose.jpeg_encode_ms.640x480.q70', 'client')}",
        f"R_ms = {fmt(jpeg_enc_s)}   # 对照；{src('pose.jpeg_encode_ms.640x480.q70', 'server')}",
        "forced_local = true",
        "[pose.nodes.infer]",
        f"L_ms = {fmt(p50('pose.infer_ms.c1.640x480', 'client', idx))}   # {src('pose.infer_ms.c1.640x480', 'client')}",
        f"R_ms = {fmt(p50('pose.infer_ms.c1.640x480', 'server', idx))}   # {src('pose.infer_ms.c1.640x480', 'server')}",
        "movable = true",
        "[pose.nodes.render]",
        "L_ms = 0.0",
        "forced_local = true",
        "[pose.edges.capture-infer]",
        f"bytes = {fmt(jpeg_bytes)}   # {src('pose.jpeg_bytes.640x480.q70', 'client')}",
        "[pose.edges.infer-render]",
        "bytes = 528   # 33×4×float32 关键点",
        "",
        "[asr]  # 单元 audio_second：C1 耦合——client 档必 zipformer / server 档必 paraformer",
        'unit = "audio_second"',
        "[asr.nodes.capture]",
        f"L_ms = {fmt(opus_enc_c)}   # {src(opus_key_c[0] if opus_key_c else 'asr.opus_encode_ms.b24000.f20', 'client')}",
        "R_ms = 0.0",
        "forced_local = true",
        "[asr.nodes.decode]",
        f"L_ms = {fmt(p50('asr.rtf.zipformer-zh-14M-int8.t2', 'client', idx) * 1000)}   # zipformer RTF×1000；{src('asr.rtf.zipformer-zh-14M-int8.t2', 'client')}",
        f"R_ms = {fmt(p50('asr.rtf.paraformer-large-int8.t2', 'server', idx) * 1000)}   # paraformer RTF×1000；{src('asr.rtf.paraformer-large-int8.t2', 'server')}",
        "movable = true",
        "[asr.nodes.caption]",
        "L_ms = 0.0",
        "forced_local = true",
        "[asr.edges.capture-decode]",
        f"bytes = {fmt(opus_bps / 8)}   # opus 实测 {fmt(opus_bps)}bps → B/s；{src('asr.opus_bps.b24000', 'client')}",
        "[asr.edges.decode-caption]",
        f"bytes = {fmt(partial_bps / 8)}   # partial 增量文本；{src(partial_key[0], 'server') if partial_key else '缺省估值'}",
        "",
        "[score]  # 单元 sentence：两端常驻，切换零加载",
        'unit = "sentence"',
        "[score.nodes.forward]",
        f"L_ms = {fmt(p50('score.laya_ms.single', 'client', idx))}   # {src('score.laya_ms.single', 'client')}",
        f"R_ms = {fmt(p50('score.laya_ms.single', 'server', idx))}   # {src('score.laya_ms.single', 'server')}",
        "movable = true",
        "[score.nodes.panel]",
        "L_ms = 0.0",
        "forced_local = true",
        "[score.edges.forward-panel]",
        "bytes = 200   # 结构化结果 <200B",
        "",
    ]
    return "\n".join(lines)


def mincut_diff(new_path: Path, old_path: Path, out_txt: Path) -> int:
    """带宽扫描 × 三支路复算 min-cut，旧→新对照。返回翻转支路次数。"""
    try:
        from common.costmodel.params import load_params
        from common.costmodel.solver import MonitorSnapshot, solve_min_cut
    except ImportError as e:
        print(f"WARN: EXT-5 solver 不可用（{e}），--compare 跳过", file=sys.stderr)
        return -1
    old_p, new_p = load_params(old_path), load_params(new_path)
    flips = 0
    lines = ["# min-cut 决策 diff（旧 → 新）｜BW 扫描 Mbps × 三支路", ""]
    for bw in BW_SCAN_MBPS:
        snap = MonitorSnapshot(bw_ewma_mbps=bw)
        so, sn = solve_min_cut(snap, old_p), solve_min_cut(snap, new_p)
        for branch in ("pose", "asr", "score"):
            a, b = so.branches[branch].side, sn.branches[branch].side
            tag = "翻转!" if a != b else "无翻转"
            if a != b:
                flips += 1
            lines.append(f"BW={bw} Mbps  {branch}: {a}({so.branches[branch].cut_cost_ms:.0f}ms) "
                         f"-> {b}({sn.branches[branch].cut_cost_ms:.0f}ms)  [{tag}]")
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return flips


def main() -> None:
    args = parse_args()
    idx = load_index(args.runs)
    if not idx:
        die("未读到任何 profiles/*.json（检查 --runs 目录）", code=3)
    code = validate(idx, args.min_n, args.max_cv, args.strict)
    if code == 3:
        raise SystemExit(3)

    out = Path(args.out) if args.out else (
        REPO_ROOT / "common" / "costmodel" / f"params_{datetime.now(timezone.utc):%Y%m%d}.toml")
    out.parent.mkdir(parents=True, exist_ok=True)
    run_ids = sorted({row["run_id"] for row in idx.values()})
    out.write_text(synth_toml(idx, run_ids), encoding="utf-8")
    print(f"[to_costmodel] 参数表 → {out}")

    # 回填产物必须能被 CostParams 加载器读取（结构自证）
    from common.costmodel.params import load_params
    load_params(out)
    print(f"[to_costmodel] CostParams 加载校验 ok（branches={len(load_params(out).branches)}）")

    if args.compare:
        diff_path = out.with_name("mincut_diff.txt")
        flips = mincut_diff(Path(args.compare), out, diff_path)
        if flips >= 0:
            print(f"[to_costmodel] 决策翻转 {flips} 支路次 → {diff_path}")

    append_index(make_run_id("profile"), "profile", "to_costmodel",
                 params_ver=out.name,
                 conclusion=f"回填 {len(idx)} 键 → {out.name}"
                            + (f"；翻转 {flips}" if args.compare and flips >= 0 else ""))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
