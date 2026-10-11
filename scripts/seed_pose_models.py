"""把 models/pose/*.tflite 预置到 site-packages/mediapipe/modules/pose_landmark/
（离线机免首跑在线下载）。用法：python scripts/seed_pose_models.py"""

from __future__ import annotations

import shutil
import sys
import sysconfig
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from common.util.config import assert_ascii_path  # noqa: E402

def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    src_dir = repo / "models" / "pose"
    dst_dir = Path(sysconfig.get_paths()["purelib"]) / "mediapipe" / "modules" / "pose_landmark"
    assert_ascii_path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_dir.glob("*.tflite"))
    if not files:
        print(f"no .tflite under {src_dir}", file=sys.stderr)
        raise SystemExit(1)
    for src in files:
        shutil.copy2(src, dst_dir / src.name)
        print(f"seeded {src.name} -> {dst_dir}")


if __name__ == "__main__":
    main()
