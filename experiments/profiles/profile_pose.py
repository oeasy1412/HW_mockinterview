"""E1.1 profile_pose.py —— BlazePose 三档×分辨率×两端 fps（L_i/R_i，04 计划 §3）。

复刻 smoke/pose/bench.py 方法：mp.solutions.pose.Pose(model_complexity=c,
static_image_mode=False)（视频跟踪模式，检测器仅首帧跑）；每档预热 warmup 帧 →
计时 n 帧；执行顺序打乱为 0→2→1（防热漂移）。

用法：
  D:\\mockinterview\\.venv\\Scripts\\python.exe experiments\\profiles\\profile_pose.py ^
      --side server --n 60 --out experiments\\results\\<run_id>

运行前置：models\\pose\\*.tflite 已预置（缺 → 退出码 2；补救 scripts\\seed_pose_models.py）
或带代理首跑自动下载。依赖 mediapipe（未装 → 友好报错退出码 2）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from profile_common import (  # noqa: E402
    REPO_ROOT, add_result, die, host_info, make_run_id, now_iso_utc, write_profile,
)

MODELS_POSE = REPO_ROOT / "models" / "pose"
DEFAULT_IMAGE = REPO_ROOT / "experiments" / "assets" / "images" / "person.jpg"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="BlazePose 三档 profiling（L_i/R_i）")
    ap.add_argument("--side", choices=("client", "server"), required=True, help="执行机角色")
    ap.add_argument("--complexity", type=int, nargs="+", default=[0, 1, 2], choices=(0, 1, 2))
    ap.add_argument("--resolution", nargs="+", default=["640x480"],
                    help="WxH，默认 640x480")
    ap.add_argument("--source", choices=("image", "camera"), default="image")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--with-pack", action=argparse.BooleanOptionalAction, default=True,
                    help="附带关键点序列化微基准（33×4×f32）")
    ap.add_argument("--out", required=True, help="run 目录 experiments\\results\\<run_id>")
    return ap.parse_args()


def require_tflite() -> None:
    files = sorted(MODELS_POSE.glob("*.tflite"))
    if len(files) < 3:
        die(f"models/pose/*.tflite 缺失（找到 {len(files)} 个，需 3 个）。"
            f"补救：python scripts\\seed_pose_models.py（或带代理首跑自动下载）", code=2)


def get_frames(args: argparse.Namespace) -> "tuple[list, tuple[int,int]]":
    try:
        import cv2
    except ImportError as e:
        die(f"opencv-contrib-python 未安装（{e}）；严禁 opencv-python 双装", code=2)
    frames: list = []
    size = (0, 0)
    if args.source == "camera":
        cap = cv2.VideoCapture(args.camera)
        ok, frame = cap.read()
        if not ok or frame is None:
            die(f"摄像头 {args.camera} 打开失败（被占用/无设备）", code=2)
        frames = [frame]  # 实流：循环复用最近帧，保证内容持续变化不必要（跟踪模式）
        size = (frame.shape[1], frame.shape[0])
    else:
        img = cv2.imread(str(Path(args.image)))
        if img is None:
            die(f"测试图读取失败: {args.image}", code=2)
        frames = [img]
        size = (img.shape[1], img.shape[0])
    return frames, size


def prepare_frames(frames: list, w: int, h: int) -> list:
    """resize+cvtColor 预处理在计时外完成——锚点口径只计 pose.process（smoke/pose/bench.py）。"""
    import cv2
    return [cv2.cvtColor(cv2.resize(f, (w, h)), cv2.COLOR_BGR2RGB) for f in frames]


def bench_complexity(mp, rgb_frames: list, complexity: int,
                     warmup: int, n: int) -> list[float]:
    """单档计时：复用同一 Pose 实例（视频跟踪模式），只计 process()。"""
    with mp.solutions.pose.Pose(model_complexity=complexity, static_image_mode=False) as pose:
        def step() -> float:
            t0 = time.perf_counter()
            for f in rgb_frames:
                pose.process(f)
            return (time.perf_counter() - t0) * 1000.0

        for _ in range(warmup):
            step()
        return [step() for _ in range(n)]


def bench_pack(n_iter: int = 10000) -> list[float]:
    """关键点序列化 33×4×f32：tobytes 编码 + frombuffer 解码，逐次 µs。"""
    import numpy as np
    kp = np.zeros((33, 4), np.float32)
    samples_us = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        raw = kp.tobytes()
        np.frombuffer(raw, dtype=np.float32).reshape(33, 4)
        samples_us.append((time.perf_counter() - t0) * 1e6)
    return samples_us


def main() -> None:
    args = parse_args()
    require_tflite()
    try:
        import mediapipe as mp
    except ImportError as e:
        die(f"mediapipe 未安装（{e}）；需要 mediapipe==0.10.21（1.x 无 legacy API，禁用）", code=2)

    frames, (src_w, src_h) = get_frames(args)
    results: list[dict] = []
    params = {"warmup": args.warmup, "n": args.n, "complexity": args.complexity,
              "resolution": args.resolution, "source": args.source,
              "src_size": f"{src_w}x{src_h}"}

    # 执行顺序打乱 0→2→1（smoke 口径，防热漂移）；帧预处理在计时外按分辨率备好
    order = sorted(args.complexity, key=lambda c: {0: 0, 2: 1, 1: 2}.get(c, 3))
    for res in args.resolution:
        w, h = (int(x) for x in res.lower().split("x"))
        rgb_frames = prepare_frames(frames, w, h)
        for c in order:
            per_frame_ms = bench_complexity(mp, rgb_frames, c, args.warmup, args.n)
            row = add_result(results, f"pose.infer_ms.c{c}.{res}", per_frame_ms, "ms")
            fps = 1000.0 / row["p50"] if row["p50"] > 0 else 0.0
            print(f"[pose] c{c} @{res}: p50={row['p50']}ms p95={row['p95']}ms "
                  f"等效fps={fps:.1f}")

    if args.with_pack:
        pack_us = bench_pack()
        row = add_result(results, "pose.keypoint_pack_us", pack_us, "us")
        print(f"[pose] keypoint pack p50={row['p50']}us")

    run_id = make_run_id("profile")
    path = write_profile(args.out, "pose", {
        "run_id": run_id, "side": args.side, "ts_utc": now_iso_utc(),
        "host": host_info(), "params": params, "results": results,
    })
    print(f"[pose] profile → {path}")


if __name__ == "__main__":
    main()
