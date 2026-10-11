"""E1.4 profile_codec.py —— JPEG/Opus/PCM 编解码耗时与字节（C_ij 输入，04 计划 §3）。

纯 OpenCV/PyAV/numpy，无模型依赖——本脚本必须真实可跑。
- JPEG：帧源 image 兜底/camera 实拍，resize 后 imencode 循环：逐帧 encode_ms 与 bytes；
  对账锚点 640×480 q70 ≈45.6KB ±15%、320×240 q70 ≈17.8KB ±15%，超界 WARN（内容差异属正常）。
- Opus：PyAV 自带 libopus 免 DLL；frame 长以 enc.frame_size 实际值为准（请求档不齐时照实记录）。
- PCM：tobytes() 循环 µs（对照档 256kbps 直传，码率为常数仅注释）。

用法：
  ...\\python.exe experiments\\profiles\\profile_codec.py --side client ^
      --n-video 200 --n-audio 500 --out experiments\\results\\<run_id>
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from profile_common import (  # noqa: E402
    REPO_ROOT, add_result, die, host_info, make_run_id, now_iso_utc, write_profile,
)

DEFAULT_IMAGE = REPO_ROOT / "experiments" / "assets" / "images" / "person.jpg"
JPEG_BYTES_ANCHOR = {("640x480", 70): (46694, 0.15), ("320x240", 70): (18227, 0.15)}
SAMPLE_RATE = 16000


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="JPEG/Opus/PCM 编解码 profiling（C_ij 输入）")
    ap.add_argument("--side", choices=("client", "server"), required=True)
    ap.add_argument("--resolutions", nargs="+", default=["640x480", "320x240"])
    ap.add_argument("--qualities", type=int, nargs="+", default=[50, 70, 85])
    ap.add_argument("--opus-bitrates", type=int, nargs="+", default=[24000, 64000])
    ap.add_argument("--opus-frame-ms", type=float, nargs="+", default=[20, 40, 60],
                    help="期望帧长档（ms）；libopus 实际档位以 enc.frame_size 为准记录")
    ap.add_argument("--n-video", type=int, default=200)
    ap.add_argument("--n-audio", type=int, default=500)
    ap.add_argument("--source", choices=("image", "camera"), default="image")
    ap.add_argument("--image", default=str(DEFAULT_IMAGE))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def get_base_frame(args: argparse.Namespace):
    import cv2
    if args.source == "camera":
        cap = cv2.VideoCapture(args.camera)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            die(f"摄像头 {args.camera} 打开失败；回退 --source image", code=2)
        return frame
    img = cv2.imread(str(args.image))
    if img is None:
        die(f"测试图读取失败: {args.image}", code=2)
    return img


def bench_jpeg(cv2, base, res: str, q: int, n: int) -> tuple[list[float], list[int], list[float]]:
    """encode n 次 → (encode_ms 列表, bytes 列表, decode_ms 列表)。"""
    w, h = (int(x) for x in res.lower().split("x"))
    frame = cv2.resize(base, (w, h))
    params = [int(cv2.IMWRITE_JPEG_QUALITY), q]
    enc_ms, sizes, dec_ms = [], [], []
    for _ in range(n):
        t0 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", frame, params)
        enc_ms.append((time.perf_counter() - t0) * 1000.0)
        if not ok:
            die("cv2.imencode 失败", code=2)
        sizes.append(len(buf))
        t1 = time.perf_counter()
        cv2.imdecode(buf, cv2.IMREAD_COLOR)
        dec_ms.append((time.perf_counter() - t1) * 1000.0)
    return enc_ms, sizes, dec_ms


def make_audio_block(n_samples: int):
    """16kHz s16 噪声+正弦混合（避免全零压缩失真）。"""
    import numpy as np
    rng = np.random.default_rng(42)
    t = np.arange(n_samples) / SAMPLE_RATE
    tone = (np.sin(2 * np.pi * 220.0 * t) * 8000).astype(np.float32)
    noise = rng.integers(-2000, 2000, n_samples).astype(np.float32)
    return np.clip(tone + noise, -32768, 32767).astype(np.int16)


def bench_opus(bitrate: int, want_frame_ms: float, n_blocks: int):
    """PyAV libopus：请求档设 frame_duration，实际帧长以 enc.frame_size 为准
    （04 计划 §3 E1.4：frame-ms 参数与 libopus 合法档不齐时以实际为准记录）。

    返回 (实际frame_ms, encode_ms 列表, 输出 bps, 包数)。
    """
    import av
    import av.audio.frame as af
    import numpy as np
    enc = av.CodecContext.create("libopus", "w")
    enc.sample_rate = SAMPLE_RATE
    enc.layout = "mono"
    enc.format = "s16"
    enc.bit_rate = bitrate
    try:  # libopus 私有选项；不支持的档位回退编码器默认（记录实际值）
        enc.options = {"frame_duration": str(int(want_frame_ms))}
    except Exception:
        pass
    # frame_size 惰性初始化：open 前为 0 → 先喂一帧探测帧激活编码器再读实际档
    probe = af.AudioFrame.from_ndarray(np.zeros((1, 960), np.int16),
                                       format="s16", layout="mono")
    probe.sample_rate = SAMPLE_RATE
    list(enc.encode(probe))
    frame_size = enc.frame_size or 960  # 每帧样本数（libopus 合法档）
    frame_ms = frame_size / SAMPLE_RATE * 1000.0
    arr = np.stack([make_audio_block(frame_size)]).astype(np.int16)  # (1, n) 单平面
    enc_ms = []
    out_bytes = 0
    out_packets = 0
    for _ in range(n_blocks):
        f = af.AudioFrame.from_ndarray(arr, format="s16", layout="mono")
        f.sample_rate = SAMPLE_RATE
        t0 = time.perf_counter()
        packets = list(enc.encode(f))
        enc_ms.append((time.perf_counter() - t0) * 1000.0)
        for p in packets:
            out_bytes += p.size
            out_packets += 1
    for p in list(enc.encode(None)):  # flush
        out_bytes += p.size
        out_packets += 1
    total_s = n_blocks * frame_size / SAMPLE_RATE
    bps = out_bytes * 8 / total_s if total_s > 0 else 0.0
    return frame_ms, enc_ms, bps, out_packets


def bench_pcm_copy(n_iter: int = 20000) -> list[float]:
    seg = make_audio_block(320)  # 20ms@16k
    samples_us = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        _ = seg.tobytes()
        samples_us.append((time.perf_counter() - t0) * 1e6)
    return samples_us


def main() -> None:
    args = parse_args()
    try:
        import cv2
    except ImportError as e:
        die(f"opencv-contrib-python 未安装（{e}）", code=2)
    try:
        import av  # noqa: F401
    except ImportError as e:
        die(f"PyAV 未安装（{e}）；Opus 段依赖 PyAV 自带 libopus", code=2)

    results: list[dict] = []
    base = get_base_frame(args)
    for res in args.resolutions:
        for q in args.qualities:
            enc_ms, sizes, dec_ms = bench_jpeg(cv2, base, res, q, args.n_video)
            row = add_result(results, f"pose.jpeg_encode_ms.{res}.q{q}", enc_ms, "ms")
            brow = add_result(results, f"pose.jpeg_bytes.{res}.q{q}", sizes, "B")
            drow = add_result(results, f"pose.jpeg_decode_ms.{res}.q{q}", dec_ms, "ms")
            line = (f"[codec] jpeg {res} q{q}: enc p50={row['p50']}ms "
                    f"bytes mean={brow['mean']:.0f}B dec p50={drow['p50']}ms")
            anchor = JPEG_BYTES_ANCHOR.get((res, q))
            if anchor:
                want, tol = anchor
                if not (want * (1 - tol) <= brow["mean"] <= want * (1 + tol)):
                    line += f"  WARN: 偏离对账锚点 {want}B ±{tol:.0%}（真实内容差异属正常，记录即可）"
            print(line)

    for bitrate in args.opus_bitrates:
        for want_ms in args.opus_frame_ms:
            frame_ms, opus_ms, bps, n_pkts = bench_opus(bitrate, want_ms, args.n_audio)
            key = f"asr.opus_encode_ms.b{bitrate}.f{round(frame_ms)}"
            row = add_result(results, key, opus_ms, "ms")
            if want_ms == args.opus_frame_ms[0]:  # bps 键全局唯一：只在首个帧长档记一次
                add_result(results, f"asr.opus_bps.b{bitrate}", [bps], "bps")
            print(f"[codec] opus b{bitrate} 请求{want_ms:.0f}ms: 实际frame={frame_ms:.2f}ms "
                  f"enc p50={row['p50']}ms bps={bps:.0f} packets={n_pkts}")

    row = add_result(results, "codec.pcm_copy_us", bench_pcm_copy(), "us")
    print(f"[codec] pcm s16 tobytes p50={row['p50']}us（对照档 256kbps 直传）")

    run_id = make_run_id("profile")
    path = write_profile(args.out, "codec", {
        "run_id": run_id, "side": args.side, "ts_utc": now_iso_utc(),
        "host": host_info(),
        "params": {"n_video": args.n_video, "n_audio": args.n_audio,
                   "resolutions": args.resolutions, "qualities": args.qualities,
                   "opus_frame_ms": args.opus_frame_ms, "source": args.source},
        "results": results,
    })
    print(f"[codec] profile → {path}")


if __name__ == "__main__":
    main()
