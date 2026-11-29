"""summarize.py —— 按 cell 切片遥测聚合为 summary.csv（列见 COLUMNS）。
--params 提供则附 mincut_predicted_tier 与 match 列（实测 vs 预测不符 = 评审议题）。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.profiles.profile_common import append_index, stats  # noqa: E402

# kind 候选（schema 冻结，扩展走 fault.*；缺失 kind 的列留空不报错）
# 列 → [(线上 kind, 数值键)]；数值键=多键 dict 事件里的取数键，None=裸数值或 fault.* 信封。
# 真实线上 kind 名（与 server/client 发射点逐一核对）：
# - net.rtt_ms 单事件双源：{"rtt_ctrl_ms","rtt_data_ms"}（控制面 :9300 / 数据面 :9000 往返），
#   按键拆 rtt_ctl/rtt_data 两列；
# - pose.fps→fps、pose.infer_ms/score.infer_ms→infer_ms、asr.rtf→rtf_last（hook 多键 dict）；
# - fault.* 是打点信封 {"v": 数值, "scene": 场景}（client profiler），统一解包 v；
# - uplink（shaper.uplink_bps / host.net_bps）为裸数值 bps。
KIND_CANDIDATES = {
    "rtt_ctl": [("net.rtt_ms", "rtt_ctrl_ms")],
    "rtt_data": [("net.rtt_ms", "rtt_data_ms")],
    "pose_fps": [("pose.fps", "fps")],
    "pose_infer": [("pose.infer_ms", "infer_ms")],
    "asr_rtf": [("asr.rtf", "rtf_last")],
    "score_ms": [("score.infer_ms", "infer_ms")],
    "uplink": [("shaper.uplink_bps", None), ("host.net_bps", None)],
    # 端到端遥测（fault.* 别名，与 run_baseline.py SEGMENTS 同源；信封解包取 v）
    "pose_e2e": [("fault.pose_e2e_ms", None)],
    "asr_first_partial": [("fault.asr_first_partial_ms", None)],
    "score_e2e": [("fault.score_e2e_ms", None)],
    # 能耗代理输入：CPU 利用率（host.cpu_pct 裸数值），缺失时 cpu_power_w_est 留空
    "cpu_pct": [("host.cpu_pct", None)],
}
COLUMNS = ["cell_id", "tier_label", "bw_target_mbps", "device", "uplink_mbps_mean",
           "rtt_ctl_p50_ms", "rtt_data_p50_ms", "pose_fps_p50", "pose_infer_p50_ms",
           "asr_rtf_p50", "score_ms_p50", "applied_ms_p50", "n_placement_changed",
           "n_epoch_reject", "subtitle_rollback_chars", "glitch_window_s", "observed_tier",
           "pose_e2e_p50_ms", "pose_e2e_p90_ms",
           "asr_first_partial_p50_ms", "asr_first_partial_p90_ms",
           "score_e2e_p50_ms", "score_e2e_p90_ms", "cpu_power_w_est"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="矩阵会话聚合 → summary.csv")
    ap.add_argument("--session", required=True, help="会话目录（含 cells_index.csv）")
    ap.add_argument("--out", default=None, help="缺省 <session>/summary.csv")
    ap.add_argument("--params", default=None,
                    help="成本参数文件；提供则附 mincut 预测档位与 match 列")
    ap.add_argument("--tdp-w", type=float, default=45.0,
                    help="CPU 热设计功率上界（W），用于能耗代理估算（默认 45）")
    return ap.parse_args()


def find_telemetry(session: Path, cell_id: str, run_id: str) -> Path | None:
    for cand in (session / cell_id / "telemetry.jsonl",
                 REPO_ROOT / "experiments" / "results" / run_id / "telemetry.jsonl"):
        if cand.is_file():
            return cand
    return None


def load_events(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict) and "_schema" not in ev:
            events.append(ev)
    return events


def side_label(placement: dict) -> str:
    if not placement:
        return ""
    sides = set(placement.values())
    if sides == {"client"}:
        return "L3"
    if sides == {"server"}:
        return "L0"
    return "MIXED"


def main() -> None:
    args = parse_args()
    session = Path(args.session)
    idx_path = session / "cells_index.csv"
    if not idx_path.is_file():
        raise SystemExit(f"ERROR: {idx_path} 不存在（先跑 run_matrix.py）")
    solver = None
    params = None
    if args.params:
        from common.costmodel.params import load_params
        from common.costmodel.solver import MonitorSnapshot, solve_min_cut
        params = load_params(args.params)

        def solver(bw_mbps: float) -> dict[str, str]:
            sol = solve_min_cut(MonitorSnapshot(bw_ewma_mbps=bw_mbps), params)
            return {b: p.side for b, p in sol.branches.items()}

    rows = []
    with idx_path.open(newline="", encoding="utf-8") as f:
        for cell in csv.DictReader(f):
            tel = find_telemetry(session, cell["cell_id"], cell["run_id"])
            vals: dict[str, list[float]] = {}
            applied: list[float] = []
            observed = ""
            manual_label = {"manual_L3": "L3", "manual_L0": "L0",
                            "static_opt": ""}.get(cell.get("tier", ""), "")
            n_changed = n_reject = n_rollback = n_glitch = 0
            if tel:
                for ev in load_events(tel):
                    kind = ev.get("kind", "")
                    value = ev.get("value")
                    # 数值提取：多键 dict 按候选键取；fault.* 信封 {"v","scene"} 解包 v；
                    # 裸数值直通；其余（str/None/不匹配键）丢弃
                    for col, cands in KIND_CANDIDATES.items():
                        for cand_kind, num_key in cands:
                            if kind != cand_kind:
                                continue
                            if isinstance(value, dict):
                                if kind.startswith("fault.") and "v" in value:
                                    num = value.get("v")
                                elif num_key is not None:
                                    num = value.get(num_key)
                                else:
                                    num = None
                            else:
                                num = value
                            if isinstance(num, (int, float)):
                                vals.setdefault(col, []).append(float(num))
                    if kind == "placement.changed":
                        n_changed += 1
                        if isinstance(value, dict):
                            if value.get("applied_ms"):
                                applied.append(float(value["applied_ms"]))
                            observed = side_label({b: a.get("side") for b, a in
                                                   (value.get("assignments") or {}).items()
                                                   if isinstance(a, dict)}) or observed
                    if kind.startswith("fault.epoch_reject"):
                        n_reject += 1
                    if kind.startswith("fault.subtitle_rollback"):
                        n_rollback += 1
                    if kind.startswith("fault.glitch"):
                        n_glitch += 1

            def p50(col: str) -> str:
                return f"{stats(vals[col])['p50']:g}" if vals.get(col) else ""

            def p90(col: str) -> str:
                return f"{stats(vals[col])['p90']:g}" if vals.get(col) else ""

            # 能耗代理口径：CPU 利用率均值 × TDP 上界（利用率×热设计功率的估算，
            # 非实测功耗）；host.cpu_pct 缺失时留空不报错。
            cpu_power_est = (f"{stats(vals['cpu_pct'])['mean'] / 100.0 * args.tdp_w:.2f}"
                             if vals.get("cpu_pct") else "")
            row = {
                "cell_id": cell["cell_id"], "tier_label": cell.get("tier", ""),
                "bw_target_mbps": cell.get("bw_target_mbps", ""),
                "device": cell.get("device", ""),
                "uplink_mbps_mean": (f"{stats(vals['uplink'])['mean'] / 1e6:.3f}"
                                     if vals.get("uplink") else ""),
                "rtt_ctl_p50_ms": p50("rtt_ctl"), "rtt_data_p50_ms": p50("rtt_data"),
                "pose_fps_p50": p50("pose_fps"), "pose_infer_p50_ms": p50("pose_infer"),
                "asr_rtf_p50": p50("asr_rtf"), "score_ms_p50": p50("score_ms"),
                "applied_ms_p50": (f"{stats([a for a in applied if a])['p50']:g}"
                                   if any(applied) else ""),
                "n_placement_changed": n_changed, "n_epoch_reject": n_reject,
                "subtitle_rollback_chars": n_rollback, "glitch_window_s": n_glitch,
                "observed_tier": observed,
                "pose_e2e_p50_ms": p50("pose_e2e"), "pose_e2e_p90_ms": p90("pose_e2e"),
                "asr_first_partial_p50_ms": p50("asr_first_partial"),
                "asr_first_partial_p90_ms": p90("asr_first_partial"),
                "score_e2e_p50_ms": p50("score_e2e"), "score_e2e_p90_ms": p90("score_e2e"),
                "cpu_power_w_est": cpu_power_est,
            }
            if solver is not None:
                try:
                    bw = float(cell.get("bw_target_mbps") or 0)
                    predicted = side_label(solver(bw)) if bw > 0 else ""
                except Exception as e:
                    predicted = f"ERR:{type(e).__name__}"
                row["mincut_predicted_tier"] = predicted
                want = row["observed_tier"] or manual_label
                row["match"] = ("✓" if predicted and want and predicted == want else "✗")
            rows.append(row)

    out = Path(args.out) if args.out else session / "summary.csv"
    cols = COLUMNS + (["mincut_predicted_tier", "match"] if solver is not None else [])
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    append_index(session.name, "matrix_cell", "summary",
                 conclusion=f"{len(rows)} cells → summary.csv")
    print(f"[summarize] {len(rows)} cells → {out}")


if __name__ == "__main__":
    main()
