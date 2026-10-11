"""Remote*Backend —— 远端推理桩（与本地后端同签名，经 DataPlaneLink）。

RemotePoseBackend: 0x10 上行 → future(0x12 ref==frame_seq)，150ms 超时 freshest-wins。
RemoteASRBackend:  transcribe=发 0x20（编码在 link 层），返回 inbox 现存增量；
                   open/close_sentence 映射句边界（0x21 EOS）。
RemoteScoreBackend: 0x30 + future(0x31 ref==sentence_id, 3s) → ScoreTimeout。
"""

from __future__ import annotations

import threading
import time as _time
from collections import deque
from concurrent.futures import Future
from dataclasses import replace
from typing import Callable

from common.backends.types import AudioChunk, Frame, Keypoints, ScoreResult, Transcription
from common.codec.keypoints import unpack_keypoints
from common.schema.messages import MsgType, Envelope
from common.util.logging import get_logger

from client.data.link import DataPlaneLink

log = get_logger("dataplane.stubs")

POSE_TIMEOUT_S = 0.150
SCORE_TIMEOUT_S = 3.0


class ScoreTimeout(TimeoutError):
    """远端评分超时（dispatcher 就地落 rule 兜底）。"""


class _FutureMap:
    """ref → Future，单锁；settle 只发生一次。"""

    def __init__(self) -> None:
        self._futures: dict[int, Future] = {}
        self._lock = threading.Lock()

    def new(self, ref: int) -> Future:
        f: Future = Future()
        with self._lock:
            self._futures[ref] = f
        return f

    def settle(self, ref: int, value) -> bool:
        with self._lock:
            f = self._futures.pop(ref, None)
        if f is not None and not f.done():
            f.set_result(value)
            return True
        return False

    def pop(self, ref: int) -> Future | None:
        with self._lock:
            return self._futures.pop(ref, None)


def _tap_link(link: DataPlaneLink, handler: Callable[[Envelope], None]) -> None:
    """把 handler 挂到 link.on_message 前部（保序链；已有回调继续执行）。"""
    if link.on_message is not None:
        base_cb = link.on_message
        link.on_message = lambda env: (handler(env), base_cb(env))
    else:
        link.on_message = handler


# ---------------------------------------------------------------------------
# 姿态


class RemotePoseBackend:
    def __init__(self, tier: str, link: DataPlaneLink, *,
                 fps_target: int = 15, quality: int = 70,
                 timeout_s: float = POSE_TIMEOUT_S) -> None:
        self.tier = tier
        self.link = link
        self.fps_target = fps_target
        self.quality = quality
        self.timeout_s = timeout_s
        self._futures = _FutureMap()
        self._latest: tuple[int, Keypoints | None] | None = None  # freshest-wins 缓存
        self._lock = threading.Lock()
        self.stats = {"sent": 0, "timeouts": 0, "stale_used": 0}
        _tap_link(link, self._on_env)

    def _on_env(self, env: Envelope) -> None:
        if env.type != MsgType.POSE_KPTS_DOWN:
            return
        _ts, seq, pts = unpack_keypoints(env.payload)
        kp = Keypoints(ts_ms=env.ts_ms, frame_seq=seq, pts=pts) if bool(env.meta.get("det", True)) else None
        with self._lock:
            self._latest = (env.ref, kp)
        self._futures.settle(env.ref, kp)

    # PoseBackend Protocol -------------------------------------------------
    def estimate(self, frame: Frame) -> Keypoints | None:
        fut = self._futures.new(frame.frame_seq)
        ok = self.link.send(MsgType.POSE_FRAME_UP, ref=frame.frame_seq,
                            meta={"w": frame.width, "h": frame.height, "q": self.quality,
                                  "fps_target": self.fps_target},
                            payload=frame.jpeg)
        if not ok:
            self._futures.pop(frame.frame_seq)
            return None
        self.stats["sent"] += 1
        try:
            return fut.result(self.timeout_s)
        except TimeoutError:
            self._futures.pop(frame.frame_seq)
            self.stats["timeouts"] += 1
            # freshest-wins 下沉到桩：期间更新 seq 的关键点已达 → 用最新者并标 stale
            with self._lock:
                latest = self._latest
            if latest is not None and latest[0] > frame.frame_seq:
                self.stats["stale_used"] += 1
                return latest[1]
            return None  # 超时 → router 保持旧骨架继续淡入，不掉链

    def warmup(self, frames: int = 3) -> None:
        return None  # server 池预热（SESSION_ACCEPT.warm）

    def reset(self) -> None:
        with self._lock:
            self._latest = None

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 语音


class RemoteASRBackend:
    """transcribe 发 0x20（编码在 link 层）并返回 inbox 现存增量；句边界经 EOS。

    sentence_id 由 client 统一分配（BranchRouter 注入 sid_provider；缺省实例内自增）。
    """

    def __init__(self, tier: str, link: DataPlaneLink, *,
                 sid_provider: Callable[[], int] | None = None) -> None:
        self.tier = tier
        self.link = link
        self.vad_state = "speech"  # BranchRouter.feed_audio 每块更新
        self._sid_provider = sid_provider
        self._sid = 0
        self._inbox: deque[Transcription] = deque()
        self._lock = threading.Lock()
        self._open_sid: int | None = None
        self.stats = {"chunks_sent": 0, "partials_rx": 0, "finals_rx": 0}
        _tap_link(link, self._on_env)

    def _on_env(self, env: Envelope) -> None:
        t: Transcription | None = None
        if env.type == MsgType.ASR_PARTIAL_DOWN:
            t = Transcription(text=env.payload.decode("utf-8"), final=False,
                              sentence_id=env.ref, ts_ms=env.ts_ms)
            self.stats["partials_rx"] += 1
        elif env.type == MsgType.ASR_FINAL_DOWN:
            t = Transcription(text=env.payload.decode("utf-8"), final=True,
                              sentence_id=env.ref, ts_ms=env.ts_ms)
            self.stats["finals_rx"] += 1
        if t is not None:
            with self._lock:
                self._inbox.append(t)

    # ASRBackend Protocol ---------------------------------------------------
    def open_sentence(self) -> int:
        if self._open_sid is None:
            self._open_sid = (self._sid_provider() if self._sid_provider
                              else self._next_sid())
        return self._open_sid

    def transcribe(self, chunk: AudioChunk) -> list[Transcription]:
        if self._open_sid is None:
            self.open_sentence()
        ok = self.link.send_audio_up(self._open_sid, chunk.payload,
                                     vad=self.vad_state, pcm_ms=int(chunk.pcm_ms))
        if ok:
            self.stats["chunks_sent"] += 1
        with self._lock:
            out = list(self._inbox)
            self._inbox.clear()
        return out

    def close_sentence(self) -> Transcription:
        sid = self._open_sid if self._open_sid is not None else self._next_sid()
        self._open_sid = None
        self.link.send_audio_up(sid, b"", vad="close", eos=True)
        # final 由下行异步到达；同步等 ≤500ms 内的 final（<500ms 预算观测点）
        deadline = _time.monotonic() + 0.5
        while _time.monotonic() < deadline:
            with self._lock:
                for i, t in enumerate(self._inbox):
                    if t.final and t.sentence_id == sid:
                        del self._inbox[i]
                        return t
            _time.sleep(0.01)
        with self._lock:
            kept = [t for t in self._inbox if not (t.final and t.sentence_id == sid)]
            self._inbox.clear()
            self._inbox.extend(kept)
        return Transcription(text="", final=True, sentence_id=sid, ts_ms=0.0)

    def reset(self) -> None:
        with self._lock:
            self._inbox.clear()

    def _next_sid(self) -> int:
        self._sid += 1
        return self._sid

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 评分


class RemoteScoreBackend:
    def __init__(self, tier: str, link: DataPlaneLink, *,
                 epoch_provider: Callable[[], int] | None = None,
                 timeout_s: float = SCORE_TIMEOUT_S) -> None:
        self.tier = tier
        self.link = link
        self.epoch_provider = epoch_provider or (lambda: 0)
        self.timeout_s = timeout_s
        self._futures = _FutureMap()
        self.stats = {"submitted": 0, "timeouts": 0}
        _tap_link(link, self._on_env)

    def _on_env(self, env: Envelope) -> None:
        if env.type != MsgType.SCORE_RESULT_DOWN:
            return
        meta = env.meta
        result = ScoreResult(
            sentence_id=env.ref,
            choice=list(meta.get("choice", [])),
            score=dict(meta.get("score", {})),
            off_topic=bool(meta.get("off_topic", False)),
            confidence=float(meta.get("confidence", 0.0)),
            engine=str(meta.get("engine", "rubric")),
        )
        self._futures.settle(env.ref, (result, float(meta.get("infer_ms", 0.0))))

    def submit(self, sentence_id: int, text: str, rubric_id: str,
               question_id: str = "") -> Future:
        """异步提交；future -> (ScoreResult, infer_ms)。超时由 dispatcher.poll 捕获。"""
        fut = self._futures.new(sentence_id)
        ok = self.link.send(MsgType.SCORE_SUBMIT_UP, ref=sentence_id,
                            meta={"rubric_id": rubric_id, "question_id": question_id,
                                  "epoch": self.epoch_provider()},
                            payload=text.encode("utf-8"))
        if not ok:
            self._futures.pop(sentence_id)
            fut.set_exception(ScoreTimeout(f"submit dropped for sid={sentence_id}"))
            return fut
        self.stats["submitted"] += 1
        return fut

    # ScoreBackend Protocol（阻塞版）------------------------------------------
    def score(self, answer: str, rubric_id: str, sentence_id: int = 0) -> ScoreResult:
        fut = self.submit(sentence_id, answer, rubric_id)
        try:
            result, _ms = fut.result(self.timeout_s)
        except TimeoutError as e:
            self.stats["timeouts"] += 1
            raise ScoreTimeout(str(e)) from e
        return replace(result, sentence_id=sentence_id)

    def warmup(self) -> None:
        return None

    def reset(self) -> None:
        return None

    def close(self) -> None:
        return None
