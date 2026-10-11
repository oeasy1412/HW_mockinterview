"""models/ → sha256 清单：stdout 输出 {relpath: {bytes, sha256}} JSON（manifest.json 入库）。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def manifest(root: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel == "manifest.json":  # 不自引用
            continue
        h = hashlib.sha256()
        size = 0
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
                size += len(chunk)
        out[rel] = {"bytes": size, "sha256": h.hexdigest()}
    return out


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models")
    print(json.dumps(manifest(root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
