"""E5.4 sync_models.py —— 冒烟目录 → 仓库模型同步 + manifest 重生成（装机 runbook 一环）。

目录映射（仓库布局与 smoke 不同名）：
  <src>/asr/models/paraformer/*  → models/asr_paraformer/     （encoder/decoder int8 + tokens.txt）
  <src>/asr/models/zipformer/*   → models/asr_zipformer14m/   （enc/dec/joiner int8 + tokens.txt）
  <src>/laya/models/laya/*       → models/laya_multilingual/laya/（647MB，safetensors+tokenizer+config）
  <src>/pose/.venv/Lib/site-packages/mediapipe/modules/pose_landmark/*.tflite → models/pose/
  <src>/pose/person.jpg          → experiments/assets/images/person.jpg

用法：
  python scripts\\sync_models.py --src "D:/体系结构/smoke" [--repo D:/mockinterview]
  python scripts\\sync_models.py --verify     # 部署机例行：manifest 全量 sha256 复核
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common.util.config import assert_ascii_path  # noqa: E402

COPY_SUFFIXES = {".onnx", ".txt", ".safetensors", ".json", ".model"}
COPY_NAMES = {"config.json", "rl_agent_config.json", "README.md", ".gitattributes"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="模型同步 + manifest（--verify 只复核）")
    ap.add_argument("--src", default=r"D:/体系结构/smoke", help="smoke 素材根目录")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--verify", action="store_true", help="只做 manifest 全量 sha256 复核")
    return ap.parse_args()


def verify(repo: Path) -> int:
    sys.path.insert(0, str(repo))
    from scripts.manifest import manifest as build_manifest
    models = repo / "models"
    man_path = models / "manifest.json"
    if not man_path.is_file():
        print(f"FAIL: {man_path} 不存在（先跑无 --verify 模式生成）", file=sys.stderr)
        return 1
    want = json.loads(man_path.read_text(encoding="utf-8"))
    have = build_manifest(models)
    if want == have:
        print(f"verify ok: {len(have)} files sha256 全部一致")
        return 0
    diff = [k for k in set(want) | set(have) if want.get(k) != have.get(k)]
    for k in sorted(diff)[:20]:
        print(f"  diff: {k} (manifest={bool(want.get(k))}, disk={bool(have.get(k))})")
    print(f"FAIL: {len(diff)} 个文件不符", file=sys.stderr)
    return 1


def copy_tree(src: Path, dst: Path, label: str) -> int:
    n = 0
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix.lower() not in COPY_SUFFIXES and f.name not in COPY_NAMES:
            continue
        rel = f.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        n += 1
    print(f"{label}: {n} files → {dst}")
    return n


def sync(src_root: Path, repo: Path) -> int:
    assert_ascii_path(repo)
    jobs = [
        (src_root / "asr" / "models" / "paraformer", repo / "models" / "asr_paraformer", "asr_paraformer"),
        (src_root / "asr" / "models" / "zipformer", repo / "models" / "asr_zipformer14m", "asr_zipformer14m"),
        (src_root / "laya" / "models" / "laya", repo / "models" / "laya_multilingual" / "laya", "laya"),
    ]
    total = 0
    for src, dst, label in jobs:
        if not src.is_dir():
            print(f"WARN: 源缺失跳过 {label}: {src}", file=sys.stderr)
            continue
        total += copy_tree(src, dst, label)
    # pose tflite：smoke pose venv site-packages → models/pose/
    tflite_src = (src_root / "pose" / ".venv" / "Lib" / "site-packages" /
                  "mediapipe" / "modules" / "pose_landmark")
    if tflite_src.is_dir():
        dst = repo / "models" / "pose"
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(tflite_src.glob("*.tflite")):
            shutil.copy2(f, dst / f.name)
            n += 1
        print(f"pose tflite: {n} files → {dst}")
        total += n
    else:
        print(f"WARN: tflite 源缺失 {tflite_src}（models/pose 若已预置可忽略）", file=sys.stderr)
    # 测试图
    person = src_root / "pose" / "person.jpg"
    if person.is_file():
        img_dst = repo / "experiments" / "assets" / "images"
        img_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(person, img_dst / "person.jpg")
        total += 1
    # manifest 重生成
    from scripts.manifest import manifest as build_manifest
    man = build_manifest(repo / "models")
    out = repo / "models" / "manifest.json"
    out.write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8")
    print(f"manifest: {len(man)} files → {out}")
    return 0 if total > 0 else 1


def main() -> int:
    args = parse_args()
    repo = Path(args.repo)
    if args.verify:
        return verify(repo)
    return sync(Path(args.src), repo)


if __name__ == "__main__":
    raise SystemExit(main())
