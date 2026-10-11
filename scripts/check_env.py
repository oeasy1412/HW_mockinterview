"""E5.1 check_env.py —— 八项自检（04 计划 §7；锁定端口 8000/8800/9000/9300/9301）。

每项打印 `[PASS/FAIL/WARN/SKIP] N. 说明`；任何 FAIL → 退出码 1（阻断启动）；
`--json` 输出机器可读结果（start 脚本判断用）。

八项：
  1 Python 与路径      版本 [3.10,3.12)；仓库根 ASCII；.venv 解释器
  2 依赖与版本         requirements.lock 钉版比对；opencv-python 禁装断言；numpy==1.26.4
  3 模型 sha256        models/manifest.json 全量流式复核；pose tflite 三件在位
  4 端口占用           server: 8000/9000/9300/9301；client: 8800（LISTEN 即冲突，报 PID）
  5 对端连通           ICMP ping + TCP 9000/8000；单机 --role both → 降级 WARN
  6 限速白名单         预设 target=media；EXEMPT_PORTS 断言；ratelimit import 关系静态扫描
                       （唯一合法调用点 client/control/executor.py；控制面/遥测面出现即 FAIL）
  7 采集设备           摄像头出帧 + 默认麦克风；server 角色预期无 → SKIP；
                       --skip-capture-check 跳过（E6.2 OBS 兜底配置专用）
  8 防火墙规则         netsh 探测 MockIntv TCP 8000/9000/9300/9301 四条（缺 → WARN + 补救指引）

用法：
  ...\\python.exe scripts\\check_env.py --role server [--peer 192.168.50.2] [--json]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata as md
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]  # scripts/ 上一层 = 仓库根
sys.path.insert(0, str(REPO_ROOT))

from common.ratelimit.policy import (  # noqa: E402
    CLIENT_UI_PORT, CONSOLE_PORT, CONTROL_PORT, EXEMPT_PORTS, MEDIA_DATA_PORT,
    TELEMETRY_PORT, assert_exempt,
)

SERVER_PORTS = [CONSOLE_PORT, MEDIA_DATA_PORT, CONTROL_PORT, TELEMETRY_PORT]
CLIENT_PORTS = [CLIENT_UI_PORT]
POSE_TFLITE = ["pose_landmark_lite.tflite", "pose_landmark_full.tflite",
               "pose_landmark_heavy.tflite"]
# 钉版硬依赖（dist 名 → import 名）；heavy 组按角色要求"在位"（版本 presence-only，
# 因 requirements.lock 为 wave1 占位，torch/mediapipe 系 wave2 终版再钉）
CORE_PINNED = {"numpy": "numpy", "opencv-contrib-python": "cv2",
               "pydantic": "pydantic", "psutil": "psutil", "websockets": "websockets",
               "networkx": "networkx", "av": "av"}
HEAVY = {"server": ["sherpa-onnx", "laya"],
         "client": ["mediapipe", "sherpa-onnx", "sounddevice", "pynput"],
         "both": ["mediapipe", "sherpa-onnx", "laya", "sounddevice", "pynput"]}
HEAVY_IMPORT = {"sherpa-onnx": "sherpa_onnx", "sounddevice": "sounddevice",
                "pynput": "pynput", "mediapipe": "mediapipe", "laya": "laya"}
IMPORT_NAME = {**CORE_PINNED, **HEAVY_IMPORT}
# ratelimit 白名单静态扫描（E5.1 第6项，B2-01⑥ 收窄）：gate 类（RateLimiter 已删、
# WeakNetShaper 降为参考实现）只许存在于 common/ratelimit 本体与 tests；生产整形
# 单点 = client.app._LinkShaper（仅用 TokenBucket，不触 gate 类），运行时另有
# _LinkShaper.set_profile 的 assert_media_only 守卫兜底。executor.py 死 import 已删，
# 不再白名单。
RL_ALLOWED = (re.compile(r"^common[/\\]ratelimit[/\\]"),
              re.compile(r"^tests[/\\]"),
              re.compile(r"^scripts[/\\]check_env\.py$"))
RL_CLASS_RE = re.compile(r"\b(RateLimiter|WeakNetShaper)\b")


class Checker:
    def __init__(self, role: str, as_json: bool) -> None:
        self.role = role
        self.as_json = as_json
        self.items: list[dict] = []
        self.failed = False

    def add(self, status: str, n: int, detail: str) -> None:
        if status == "FAIL":
            self.failed = True
        self.items.append({"n": n, "status": status, "detail": detail})
        if not self.as_json:
            print(f"[{status}] {n}. {detail}")

    @property
    def exit_ok(self) -> bool:
        return not self.failed


def check_1_python(c: Checker) -> None:
    v = sys.version_info
    ver = f"{v.major}.{v.minor}.{v.micro}"
    if not ((3, 10) <= (v.major, v.minor) < (3, 12)):
        ver += " (需 3.10–3.11.x)"
    exe = sys.executable
    try:
        REPO_ROOT.as_posix().encode("ascii")
        repo_ascii = True
    except UnicodeEncodeError:
        repo_ascii = False
    in_venv = ".venv" in exe
    ok = (3, 10) <= (v.major, v.minor) < (3, 12) and repo_ascii and in_venv
    c.add("PASS" if ok else "FAIL", 1,
          f"python {ver} @ {exe} (ASCII path {'ok' if repo_ascii else 'BAD: ' + REPO_ROOT.as_posix()}, "
          f"venv {'ok' if in_venv else 'MISSING'})")


def check_2_deps(c: Checker) -> None:
    problems: list[str] = []
    # opencv-python 双装断言（smoke 坑 #4：双装互踩，只许 contrib）
    installed = set()
    for d in md.distributions():
        try:
            name = d.metadata["Name"]
            if name:
                installed.add(name.lower())
        except Exception:
            continue
    if "opencv-python" in installed:
        problems.append("opencv-python 已安装（与 contrib 双装互踩）→ pip uninstall opencv-python")
    try:
        lock = (REPO_ROOT / "requirements.lock").read_text(encoding="utf-8")
    except OSError:
        lock = ""
    for dist, mod in CORE_PINNED.items():
        try:
            ver = md.version(dist)
            m = re.search(rf"^{re.escape(dist)}==([^\s#]+)", lock, re.M)
            want = m.group(1) if m else None
            if want and ver != want:
                problems.append(f"{dist} {ver} != 钉版 {want}")
            if dist == "numpy" and ver != "1.26.4":
                problems.append(f"numpy 必须 1.26.4，实为 {ver}")
        except md.PackageNotFoundError:
            problems.append(f"缺核心依赖 {dist}")
    for mod in CORE_PINNED.values():
        try:
            importlib.import_module(mod)
        except Exception as e:
            problems.append(f"import {mod} 失败: {type(e).__name__}")
    heavy_need = HEAVY[c.role]
    missing = []
    for dist in heavy_need:
        try:
            md.version(dist)
            importlib.import_module(IMPORT_NAME.get(dist, dist.replace("-", "_")))
        except Exception:
            missing.append(dist)
    if missing:
        problems.append(f"角色 {c.role} 缺 heavy 依赖: {', '.join(missing)}")
    if problems:
        c.add("FAIL", 2, "deps: " + "; ".join(problems))
    else:
        c.add("PASS", 2, f"deps pinned ok; opencv-python absent; heavy({c.role}) "
                         f"{len(heavy_need)}/{len(heavy_need)} present")


def check_3_manifest(c: Checker) -> None:
    manifest_path = REPO_ROOT / "models" / "manifest.json"
    if not manifest_path.is_file():
        c.add("FAIL", 3, "models/manifest.json 缺失"
                         "（补救：python scripts\\manifest.py models\\ > models\\manifest.json）")
        return
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad, n_ok = [], 0
    for rel, meta in sorted(man.items()):
        f = REPO_ROOT / "models" / rel  # manifest 键相对 models/（manifest.json 位于其内）
        if not f.is_file():
            bad.append(f"{rel} 缺文件")
            continue
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != meta.get("sha256"):
            bad.append(f"{rel} sha256 不符")
        else:
            n_ok += 1
    tflite_missing = [t for t in POSE_TFLITE
                      if not (REPO_ROOT / "models" / "pose" / t).is_file()]
    if bad or tflite_missing:
        c.add("FAIL", 3, f"manifest {n_ok}/{len(man)} sha256 ok; "
                         f"问题: {'; '.join(bad + tflite_missing)}；"
                         f"补救：python scripts\\sync_models.py --verify")
    else:
        c.add("PASS", 3, f"manifest {n_ok}/{len(man)} files sha256 ok; pose tflite 3/3")


def _listening_ports() -> dict[int, int]:
    import psutil
    occupied: dict[int, int] = {}
    for conn in psutil.net_connections(kind="inet"):
        if conn.status == psutil.CONN_LISTEN and conn.laddr:
            occupied.setdefault(conn.laddr.port, conn.pid or 0)
    return occupied


def check_4_ports(c: Checker) -> None:
    ports = SERVER_PORTS if c.role in ("server", "both") else CLIENT_PORTS
    if c.role == "both":
        ports = sorted(set(SERVER_PORTS) | set(CLIENT_PORTS))
    occupied = _listening_ports()
    hits = [f"{p}(pid {occupied[p]})" for p in ports if p in occupied]
    if hits:
        c.add("FAIL", 4, f"ports 冲突: {', '.join(hits)}（多为上次进程未关；taskkill /PID <pid> /F）")
    else:
        c.add("PASS", 4, f"ports {'/'.join(map(str, ports))} free")


def check_5_peer(c: Checker, peer: str | None) -> None:
    if c.role == "both":
        c.add("WARN", 5, "单机 --role both：对端连通性检查跳过（双机项单机降级）")
        return
    if not peer:
        c.add("WARN", 5, "未指定 --peer：对端连通性检查跳过（双机项单机降级；双机部署请带 --peer）")
        return
    ok_msgs: list[str] = []
    fail_msgs: list[str] = []
    r = subprocess.run(["ping", "-n", "1", "-w", "1000", peer],
                       capture_output=True, text=True, encoding="locale", errors="replace")
    (ok_msgs if r.returncode == 0 else fail_msgs).append("icmp")
    for port in (MEDIA_DATA_PORT, CONSOLE_PORT):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        try:
            s.connect((peer, port))
            ok_msgs.append(f"tcp{port}")
        except Exception:
            fail_msgs.append(f"tcp{port}")
        finally:
            s.close()
    if fail_msgs:
        c.add("WARN", 5,
              f"peer {peer}: {'+'.join(ok_msgs) or 'icmp fail'}；失败: {', '.join(fail_msgs)}"
              f"（对端服务未起时 tcp 探测失败属预期；icmp 不通查网线/IP）")
    else:
        c.add("PASS", 5, f"peer {peer} icmp+tcp9000+tcp8000 ok")


def check_6_ratelimit_whitelist(c: Checker) -> None:
    problems: list[str] = []
    # (a) 端口常量与排除名单断言
    if MEDIA_DATA_PORT != 9000 or EXEMPT_PORTS != {8000, 8800, 9300, 9301}:
        problems.append(f"policy 常量异常: media={MEDIA_DATA_PORT} exempt={sorted(EXEMPT_PORTS)}")
    for p in sorted(EXEMPT_PORTS):
        try:
            assert_exempt(p)
        except Exception as e:
            problems.append(f"exempt 断言失败 {p}: {e}")
    # (b) 预设文件 target=media 声明（限速只许 :9000 的配置面证据）
    import tomllib
    preset_dir = REPO_ROOT / "configs" / "profiles"
    if preset_dir.is_dir():
        for f in sorted(preset_dir.glob("*.toml")):
            try:
                data = tomllib.loads(f.read_text(encoding="utf-8")).get("weaknet", {})
            except tomllib.TOMLDecodeError as e:
                problems.append(f"{f.name} TOML 解析失败: {e}")
                continue
            if float(data.get("rate_mbps", 0) or 0) > 0 or float(data.get("latency_ms", 0) or 0) > 0:
                if data.get("target") != "media":
                    problems.append(f"{f.name}: 限速预设缺 target=\"media\" 声明")
    else:
        problems.append("configs/profiles/ 缺失（限速预设未部署）")
    # (c) import 关系静态扫描：业务代码只许 client/control/executor.py 挂 shaper/limiter
    offenders = []
    for py in REPO_ROOT.rglob("*.py"):
        rel = py.relative_to(REPO_ROOT).as_posix()
        if rel.startswith(".venv") or rel.startswith("experiments/results"):
            continue
        if any(rx.match(rel) for rx in RL_ALLOWED):
            continue
        try:
            text = py.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "common.ratelimit" in text and RL_CLASS_RE.search(text):
            offenders.append(rel)
    if offenders:
        problems.append(f"ratelimit 越界引用 gate 类（只许 common/ratelimit 与 tests；"
                        f"生产整形走 client.app._LinkShaper/TokenBucket）: "
                        f"{', '.join(offenders)}")
    if problems:
        c.add("FAIL", 6, "ratelimit whitelist: " + "; ".join(problems))
    else:
        c.add("PASS", 6, "ratelimit whitelist ok (media only, 9300/9301/8000/8800 excluded)")


def check_7_capture(c: Checker, skip: bool) -> None:
    if c.role == "server":
        c.add("SKIP", 7, "camera/mic: no device check on server (expected, role=server)")
        return
    if skip:
        c.add("SKIP", 7, "camera/mic: --skip-capture-check（E6.2 OBS/预录兜底配置）")
        return
    problems: list[str] = []
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            problems.append("摄像头 0 出帧失败（被会议软件占用/未接/驱动）")
    except Exception as e:
        problems.append(f"摄像头检查异常: {e}")
    try:
        import sounddevice as sd
        idx = sd.default.device[0] if sd.default.device else None
        if idx is None or idx < 0:
            problems.append("无默认输入麦克风")
        else:
            dev = sd.query_devices(idx)
            if int(dev["max_input_channels"]) <= 0:
                problems.append("默认输入 max_input_channels=0")
    except Exception as e:
        problems.append(f"麦克风检查异常: {e}")
    status = "WARN" if c.role == "both" else "FAIL"  # 单机 both：如实降级标注
    c.add(status if problems else "PASS", 7,
          ("camera/mic: " + "; ".join(problems)) if problems
          else "camera 出帧 ok + 默认麦克风在位")


def check_8_firewall(c: Checker) -> None:
    missing = []
    for p in SERVER_PORTS:
        r = subprocess.run(
            ["netsh", "advfirewall", "firewall", "show", "rule", f"name=MockIntv TCP {p}"],
            capture_output=True, text=True, encoding="locale", errors="replace")
        if r.returncode != 0 or "No rules match" in (r.stdout or ""):
            missing.append(str(p))
    if missing:
        c.add("WARN", 8, f"firewall rules 缺 {', '.join(missing)}/4"
                         f"（server 机管理员执行 scripts\\firewall_rules.ps1；非管理员或 client 机可忽略）")
    else:
        c.add("PASS", 8, f"firewall rules {len(SERVER_PORTS)}/{len(SERVER_PORTS)} present")


def main() -> None:
    ap = argparse.ArgumentParser(description="八项环境自检（FAIL → 退出码 1 阻断启动）")
    ap.add_argument("--role", choices=("server", "client", "both"), required=True)
    ap.add_argument("--peer", help="对端 IP（双机部署）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--skip-capture-check", action="store_true",
                    help="跳过第 7 项（E6.2 演示兜底配置专用，仅 client 角色）")
    args = ap.parse_args()
    c = Checker(args.role, args.json)
    check_1_python(c)
    check_2_deps(c)
    check_3_manifest(c)
    check_4_ports(c)
    check_5_peer(c, args.peer)
    check_6_ratelimit_whitelist(c)
    check_7_capture(c, args.skip_capture_check)
    check_8_firewall(c)
    if args.json:
        print(json.dumps({"role": args.role, "ok": c.exit_ok, "items": c.items},
                         ensure_ascii=False, indent=2))
    else:
        verdict = "ALL CLEAR" if c.exit_ok else "FAILED（阻断启动）"
        print(f"check_env role={args.role}: {verdict}")
    raise SystemExit(0 if c.exit_ok else 1)


if __name__ == "__main__":
    main()
