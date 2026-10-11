"""profiling 公共脚手架（04 计划 §1.2/§1.3）：

- make_run_id()      run_id = {UTC yyyyMMdd'T'HHmm}Z_{label}_{git短hash}
- stats(samples)     纯 Python mean/p50/p95/min/max/std（n<2 时 std=0）
- add_result()       samples → §1.3 results 行（键=参数键总表 §1.4 全局唯一）
- write_profile()    写 experiments/results/<run_id>/profiles/<name>.json
                     + 追加 experiments/index.csv（入库，kind=profile）
- host_info()/git_rev()  环境记录项

实验纪律：机器时间先对时，wall_ms 才可比（§1.2）。
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "experiments" / "results"
INDEX_CSV = REPO_ROOT / "experiments" / "index.csv"
INDEX_COLUMNS = [
    "run_id", "date_utc", "kind", "scene", "params_ver", "git_rev", "one_line_conclusion",
]

# ---------------------------------------------------------------------------
# §1.4 参数键总表（L_i / R_i / C_ij ↔ 键 ↔ 产出脚本）。to_costmodel.py 的必需键
# 清单与校验共用此表；弱PC 侧值 = L_i，强PC 侧值 = R_i（side 字段区分）。
# required=True 的键是成本参数回填的硬依赖（缺 → to_costmodel 退出码 3）。
# ---------------------------------------------------------------------------
PARAM_SPECS: dict[str, dict[str, Any]] = {
    "pose.infer_ms.c0.640x480":  {"unit": "ms",   "producer": "profile_pose",  "required": True},
    "pose.infer_ms.c1.640x480":  {"unit": "ms",   "producer": "profile_pose",  "required": True},
    "pose.infer_ms.c2.640x480":  {"unit": "ms",   "producer": "profile_pose",  "required": True},
    "pose.infer_ms.c0.320x240":  {"unit": "ms",   "producer": "profile_pose",  "required": False},
    "pose.infer_ms.c1.320x240":  {"unit": "ms",   "producer": "profile_pose",  "required": False},
    "pose.infer_ms.c2.320x240":  {"unit": "ms",   "producer": "profile_pose",  "required": False},
    "pose.keypoint_pack_us":     {"unit": "us",   "producer": "profile_pose",  "required": False},
    "pose.jpeg_encode_ms.640x480.q70": {"unit": "ms", "producer": "profile_codec", "required": True},
    "pose.jpeg_encode_ms.320x240.q70": {"unit": "ms", "producer": "profile_codec", "required": True},
    "pose.jpeg_decode_ms.640x480.q70": {"unit": "ms", "producer": "profile_codec", "required": False},
    "pose.jpeg_decode_ms.320x240.q70": {"unit": "ms", "producer": "profile_codec", "required": False},
    "pose.jpeg_bytes.640x480.q70":     {"unit": "B",  "producer": "profile_codec", "required": True, "aggregate": True},
    "pose.jpeg_bytes.320x240.q70":     {"unit": "B",  "producer": "profile_codec", "required": True, "aggregate": True},
    "asr.rtf.paraformer-large-int8.t2": {"unit": "ratio", "producer": "profile_asr", "required": True},
    "asr.rtf.paraformer-large-int8.t4": {"unit": "ratio", "producer": "profile_asr", "required": False},
    "asr.rtf.zipformer-zh-14M-int8.t2": {"unit": "ratio", "producer": "profile_asr", "required": True},
    "asr.first_partial_ms.paraformer-large-int8.t2": {"unit": "ms", "producer": "profile_asr", "required": False},
    "asr.first_partial_ms.zipformer-zh-14M-int8.t2": {"unit": "ms", "producer": "profile_asr", "required": False},
    "asr.partial_bps.paraformer-large-int8": {"unit": "bps", "producer": "profile_asr", "required": False, "aggregate": True},
    "asr.partial_bps.zipformer-zh-14M-int8": {"unit": "bps", "producer": "profile_asr", "required": False, "aggregate": True},
    "asr.opus_encode_ms.b24000": {"unit": "ms",  "producer": "profile_codec", "required": False},
    "asr.opus_bps.b24000":       {"unit": "bps", "producer": "profile_codec", "required": True, "aggregate": True},
    "codec.pcm_copy_us":         {"unit": "us",  "producer": "profile_codec", "required": False},
    "score.laya_ms.single":      {"unit": "ms",  "producer": "profile_laya",  "required": True},
    "score.laya_ms.triple":      {"unit": "ms",  "producer": "profile_laya",  "required": True},
    "score.load_ms":             {"unit": "ms",  "producer": "profile_laya",  "required": False, "aggregate": True},
    "score.rule_us":             {"unit": "us",  "producer": "profile_laya",  "required": False},
    "host.net_up_mbps.baseline": {"unit": "Mbps", "producer": "calibrate_net(手动 iperf3)", "required": False},
}

REQUIRED_KEYS = tuple(k for k, v in PARAM_SPECS.items() if v["required"])


def ensure_repo_on_path() -> None:
    """脚本直跑时 sys.path[0]=脚本目录；把仓库根插到最前以便 import common.*。"""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def git_rev() -> str:
    """git 短 hash（8 位）；非 git 环境 → "unknown"。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=5,
        )
        rev = out.stdout.strip()
        return rev if out.returncode == 0 and rev else "unknown"
    except Exception:
        return "unknown"


def make_run_id(label: str = "profile") -> str:
    """run_id = {UTC yyyyMMdd'T'HHmm}Z_{label}_{git8}（§1.2）。"""
    utc = datetime.now(timezone.utc)
    return f"{utc.strftime('%Y%m%dT%H%M')}Z_{label}_{git_rev()}"


def now_wall_ms() -> int:
    return int(time.time() * 1000)


def now_iso_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def host_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cpu_model": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    try:
        import psutil
        info["logical_cores"] = psutil.cpu_count(logical=True)
    except Exception:
        info["logical_cores"] = os.cpu_count()
    return info


def _percentile(sorted_samples: Sequence[float], q: float) -> float:
    """线性插值分位数（numpy 默认口径），q∈[0,100]。"""
    if not sorted_samples:
        raise ValueError("percentile of empty samples")
    if len(sorted_samples) == 1:
        return float(sorted_samples[0])
    pos = (len(sorted_samples) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_samples) - 1)
    frac = pos - lo
    return float(sorted_samples[lo]) * (1.0 - frac) + float(sorted_samples[hi]) * frac


def stats(samples: Iterable[float]) -> dict[str, float]:
    """mean/p50/p90/p95/p99/min/max/std（纯 Python；n<2 时 std=0）。
    §1.3 schema 键全保留，p90/p99 为基线预算核查（P50/P90/P99）补充键。"""
    vals = [float(x) for x in samples]
    if not vals:
        raise ValueError("stats() of empty samples")
    n = len(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1) if n >= 2 else 0.0
    s = sorted(vals)
    return {
        "n": n,
        "mean": round(mean, 4),
        "p50": round(_percentile(s, 50), 4),
        "p90": round(_percentile(s, 90), 4),
        "p95": round(_percentile(s, 95), 4),
        "p99": round(_percentile(s, 99), 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "std": round(var ** 0.5, 4),
    }


def add_result(results: list[dict[str, Any]], key: str, samples: Sequence[float],
               unit: str) -> dict[str, float]:
    """samples → §1.3 results 行并追加进 results（键=参数键总表 §1.4）。"""
    st = stats(samples)
    row = {"key": key, "unit": unit}
    row.update(st)
    results.append(row)
    return row


def append_index(run_id: str, kind: str, scene: str, *, params_ver: str = "",
                 conclusion: str = "") -> None:
    """追加 experiments/index.csv（入库；报告数字沿 index → summary → telemetry 追溯）。"""
    exists = INDEX_CSV.is_file()
    INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(INDEX_COLUMNS)
        w.writerow([run_id, now_iso_utc(), kind, scene, params_ver, git_rev(), conclusion])


def write_profile(out_dir: str | Path, name: str, payload: dict[str, Any]) -> Path:
    """写 experiments/results/<run_id>/profiles/<name>.json（§1.3 schema）+ index.csv 行。

    payload 必含 run_id/side/results；本函数补齐 schema/name/ts_utc/git_rev/host 缺省。
    """
    run_id = payload.get("run_id") or make_run_id()
    run_dir = Path(out_dir)
    prof_dir = run_dir / "profiles"
    prof_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": "profile/1",
        "name": name,
        "side": payload.get("side", "client"),
        "run_id": run_id,
        "ts_utc": payload.get("ts_utc", now_iso_utc()),
        "git_rev": payload.get("git_rev", git_rev()),
        "host": payload.get("host", host_info()),
        "params": payload.get("params", {}),
    }
    for extra in ("gate", "notes"):
        if extra in payload:
            doc[extra] = payload[extra]
    doc["results"] = payload["results"]
    out_path = prof_dir / f"{name}.json"
    out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    n_rows = len(payload["results"])
    append_index(run_id, "profile", name,
                 conclusion=f"{name}: {n_rows} keys, side={doc['side']}")
    return out_path


def die(msg: str, code: int = 2) -> "NoReturn":  # type: ignore[name-defined]
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)
