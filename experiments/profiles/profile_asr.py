"""E1.2 profile_asr.py —— paraformer/zipformer RTF × 线程 × 两端（L_i/R_i，04 计划 §3）。

复刻 smoke/asr/smoke_asr.py 管线（sherpa-onnx 1.13.x 新 API）：wav 按 100ms（1600 采样）
分块模拟实时流；RTF = 推理墙钟 / 音频时长；repeat 取中位。
弱PC 侧 paraformer 是闸门测量：RTF > 0.5 → JSON 顶层 "gate": "paraformer-forbidden-on-client"。

用法：
  ...\\python.exe experiments\\profiles\\profile_asr.py --side server ^
      --model paraformer-large-int8 --threads 2 --repeat 5 --out experiments\\results\\<run_id>

依赖 sherpa-onnx==1.13.8；缺模型文件 → 退出码 2（补救 scripts\\sync_models.py）。
"""

from __future__ import annotations

import argparse
import time
import wave
from pathlib import Path

from profile_common import (  # noqa: E402
    REPO_ROOT, add_result, die, host_info, make_run_id, now_iso_utc, write_profile,
)

MODEL_DIRS = {
    "paraformer-large-int8": REPO_ROOT / "models" / "asr_paraformer",
    "zipformer-zh-14M-int8": REPO_ROOT / "models" / "asr_zipformer14m",
}
DEFAULT_AUDIO_DIR = REPO_ROOT / "experiments" / "assets" / "audio"
SAMPLE_RATE = 16000
CHUNK = 1600  # 100ms 模拟实时流


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="sherpa-onnx 流式 ASR RTF profiling")
    ap.add_argument("--side", choices=("client", "server"), required=True)
    ap.add_argument("--model", action="append", required=True,
                    choices=tuple(MODEL_DIRS), help="可多次出现")
    ap.add_argument("--threads", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--repeat", type=int, default=5, help="每配置重复次数，取中位")
    ap.add_argument("--audio", default=str(DEFAULT_AUDIO_DIR),
                    help="16kHz mono wav 文件或目录（缺省取 assets/audio 第一个 wav）")
    ap.add_argument("--with-partial", action=argparse.BooleanOptionalAction, default=True,
                    help="附带 partial 增量文本码率测量（LCP 差法）")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def find_wav(path: Path) -> Path:
    if path.is_file():
        return path
    wavs = sorted(path.glob("*.wav"))
    if not wavs:
        die(f"未找到测试音频：{path}（需 16kHz mono wav；可放 experiments/assets/audio/）", code=2)
    return wavs[0]


def load_wav(path: Path) -> "tuple[bytes, int]":
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != SAMPLE_RATE or w.getnchannels() != 1:
            die(f"{path} 需 16kHz mono，实为 {w.getframerate()}Hz/{w.getnchannels()}ch "
                f"（归一：ffmpeg -i in -ar 16000 -ac 1 out.wav）", code=2)
        return w.readframes(w.getnframes()), w.getnframes()


def make_recognizer(recognizer_cls, model: str, threads: int):
    """sherpa-onnx 1.13.x 构造（smoke 实测 API：encoder=/decoder= 改名后写法）。"""
    d = MODEL_DIRS[model]
    if model == "paraformer-large-int8":
        for f in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx"):
            if not (d / f).is_file():
                die(f"缺模型文件 {d / f}（补救：python scripts\\sync_models.py）", code=2)
        return recognizer_cls.from_paraformer(
            tokens=str(d / "tokens.txt"), encoder=str(d / "encoder.int8.onnx"),
            decoder=str(d / "decoder.int8.onnx"), num_threads=threads, provider="cpu")
    for f in ("tokens.txt", "encoder-epoch-99-avg-1.int8.onnx",
              "decoder-epoch-99-avg-1.int8.onnx", "joiner-epoch-99-avg-1.int8.onnx"):
        if not (d / f).is_file():
            die(f"缺模型文件 {d / f}（补救：python scripts\\sync_models.py）", code=2)
    return recognizer_cls.from_transducer(
        tokens=str(d / "tokens.txt"),
        encoder=str(d / "encoder-epoch-99-avg-1.int8.onnx"),
        decoder=str(d / "decoder-epoch-99-avg-1.int8.onnx"),
        joiner=str(d / "joiner-epoch-99-avg-1.int8.onnx"),
        num_threads=threads, provider="cpu")


def lcp_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def run_once(recognizer, pcm: bytes) -> dict:
    """一次流式解码：返回 wall_ms / first_partial_ms / final 文本 / partial 增量字节。"""
    import numpy as np
    samples = np.frombuffer(pcm, dtype=np.int16)
    stream = recognizer.create_stream()
    first_partial_ms = None
    last_text = ""
    partial_bytes = 0
    n_partials = 0
    t0 = time.perf_counter()
    for i in range(0, len(samples), CHUNK):
        stream.accept_waveform(SAMPLE_RATE, samples[i:i + CHUNK])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        text = recognizer.get_result(stream)
        if text and text != last_text:
            if first_partial_ms is None:
                first_partial_ms = (time.perf_counter() - t0) * 1000.0
            partial_bytes += len(text[lcp_len(last_text, text):].encode("utf-8"))
            last_text = text
            n_partials += 1
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    final = recognizer.get_result(stream)
    return {"wall_ms": wall_ms, "first_partial_ms": first_partial_ms,
            "final": final, "partial_bytes": partial_bytes, "n_partials": n_partials}


def main() -> None:
    args = parse_args()
    try:
        import sherpa_onnx
    except ImportError as e:
        die(f"sherpa-onnx 未安装（{e}）；需要 sherpa-onnx==1.13.8", code=2)

    wav_path = find_wav(Path(args.audio))
    pcm, n_frames = load_wav(wav_path)
    audio_s = n_frames / SAMPLE_RATE
    print(f"[asr] audio={wav_path.name} {audio_s:.2f}s")

    results: list[dict] = []
    gate = None
    for model in args.model:
        for threads in args.threads:
            print(f"[asr] {model} threads={threads} loading...")
            t_load = time.perf_counter()
            rec = make_recognizer(sherpa_onnx.OnlineRecognizer, model, threads)
            load_s = time.perf_counter() - t_load
            rtfs, fp_ms, pbytes = [], [], []
            final_text = ""
            for r in range(args.repeat):
                out = run_once(rec, pcm)
                rtfs.append(out["wall_ms"] / 1000.0 / audio_s)
                if out["first_partial_ms"] is not None:
                    fp_ms.append(out["first_partial_ms"])
                pbytes.append(out["partial_bytes"])
                final_text = out["final"]
                print(f"  rep{r + 1}: rtf={rtfs[-1]:.4f} wall={out['wall_ms']:.0f}ms "
                      f"first_partial={out['first_partial_ms'] and round(out['first_partial_ms'])}ms")
            del rec  # 释放 ONNX 会话再换线程数
            key = f"asr.rtf.{model}.t{threads}"
            row = add_result(results, key, rtfs, "ratio")
            if fp_ms:
                add_result(results, f"asr.first_partial_ms.{model}.t{threads}", fp_ms, "ms")
            if args.with_partial:
                bps = [b / audio_s for b in pbytes]
                add_result(results, f"asr.partial_bps.{model}", bps, "bps")
            print(f"[asr] {key}: median={row['p50']} load={load_s:.2f}s "
                  f"final={final_text[:40]!r}")
            if args.side == "client" and model == "paraformer-large-int8" and row["p50"] > 0.5:
                gate = "paraformer-forbidden-on-client"
                print(f"[asr] GATE: 弱PC paraformer RTF={row['p50']} > 0.5 → 禁用档判据固化")

    run_id = make_run_id("profile")
    doc = {"run_id": run_id, "side": args.side, "ts_utc": now_iso_utc(),
           "host": host_info(),
           "params": {"repeat": args.repeat, "threads": args.threads,
                      "audio": wav_path.name, "audio_s": round(audio_s, 3),
                      "chunk_ms": CHUNK / SAMPLE_RATE * 1000},
           "results": results}
    if gate:
        doc["gate"] = gate
    path = write_profile(args.out, "asr", doc)
    print(f"[asr] profile → {path}")


if __name__ == "__main__":
    main()
