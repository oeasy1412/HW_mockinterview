"""BranchRouter —— client 侧三支路放置执行器（状态机接缝）。
apply：epoch 单调检查 + 逐支路 diff；pose 双跑交叉淡入、asr 句边界改订阅、score 句边界原子切换；fail_l3 安全阀 epoch'=0x8000_0000|(epoch+1)；数据流入口 feed_*、回调出口接 UI/host。"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import numpy as np
from pydantic import BaseModel

from common.backends.types import AudioChunk, Frame, Keypoints, ScoreResult, Transcription
from common.schema.placement import (
    PlacementConfig, SCORE_SERVER_TIER, l3_failback_placement, valve_epoch,
)
from common.util.clock import MonoClock
from common.util.logging import get_logger

from client.router.subtitle_anchor import SubtitleAnchor
from client.monitor.profiler import prof

log = get_logger("dataplane.router")

CROSSFADE_WINDOW_MS = 300
CROSSFADE_EXTEND_MS = 150
CROSSFADE_HARD_CAP_MS = 800

DETAIL_SKIPPED = "skipped"
DETAIL_RETIRED = "retiered"
DETAIL_CROSSFADED = "crossfaded"
DETAIL_ROLLED_BACK = "rolled-back"
DETAIL_RESUBSCRIBED = "resubscribed"
DETAIL_MODEL_SWAPPED = "model-swapped"
DETAIL_SENTENCE_BOUNDARY = "sentence-boundary"

_KEYPOINTS_SHAPE = (33, 4)


def _build_sentence_gate():
    """句门懒建：SileroVAD 不可用（无 torch）时能量阈值确定性兜底。"""
    from client.capture.vad import SentenceGate, SileroVAD
    try:
        return SentenceGate(SileroVAD())
    except Exception:  # noqa: BLE001
        log.warning("SileroVAD unavailable; falling back to RMS energy gate")
        return SentenceGate(None)


class PlacementAck(BaseModel):
    epoch: int
    ok: bool
    applied_ms: dict[str, float]  # {"pose":12.3,"asr":88.1,"score":0.4}
    detail: dict[str, str]  # 无变化支路="skipped"


class BranchRouter:
    """三支路当前状态 + 切换语义。apply/feed_* 可跨线程调用（内部 RLock）。"""

    def __init__(
        self,
        initial: PlacementConfig,
        *,
        clock: MonoClock | None = None,
        pose_local: dict[str, Any] | None = None,   # tier -> LocalPoseBackend
        pose_remote: Any = None,                    # RemotePoseBackend
        asr_local: dict[str, Any] | None = None,    # tier -> LocalASRBackend
        asr_remote: Any = None,
        score_local: dict[str, Any] | None = None,  # tier -> ScoreBackend
        score_remote: Any = None,                   # RemoteScoreBackend
        smoother: Any = None,      # EmaSmoother
        crossfade: Any = None,     # CrossfadeBuffer
        action_rules: Any = None,  # ActionRules
        anchor: SubtitleAnchor | None = None,
        dispatcher: Any = None,    # SentenceDispatcher
        sync_sender: Callable[[str, int, float], Any] | None = None,  # 0x13 (to, epoch, alpha)
        on_subtitle: Callable[[int, str | None, bool, float], None] | None = None,
        on_pose: Callable[[Keypoints, str], None] | None = None,      # (kpts, "local"|"remote")
        on_action: Callable[[str, str, float], None] | None = None,
        on_score: Callable[[ScoreResult], None] | None = None,
        on_status: Callable[[dict], None] | None = None,
        sentence_gate: Any | None = None,  # 句门注入（测试桩）；None=首块音频懒建
        kpts_uplink: Callable[[Keypoints, str, float], None] | None = None,  # (kp, tier, infer_ms)
        rubric_provider: Callable[[], str] | None = None,  # 当前题评分口径（题库轮换单点）
        score_client_async_submit: Callable | None = None,  # 本机 laya 异步提交缝（app 注入）
    ) -> None:
        self.clock = clock or MonoClock()
        self._rubric_provider = rubric_provider or (lambda: "default")
        self._score_client_async_submit = score_client_async_submit
        self._lock = threading.RLock()
        self._epoch = initial.epoch
        self.placement = initial
        self.pose_local = pose_local or {}
        self.pose_remote = pose_remote
        self.asr_local = asr_local or {}
        self.asr_remote = asr_remote
        self.score_local = score_local or {}
        self.score_remote = score_remote
        self.smoother = smoother
        self.crossfade = crossfade
        self.action_rules = action_rules
        self.anchor = anchor or SubtitleAnchor()
        self.dispatcher = dispatcher
        self.sync_sender = sync_sender
        self.on_subtitle = on_subtitle
        self.on_pose = on_pose
        self.on_action = on_action
        self.on_score = on_score
        self.on_status = on_status
        self.sentence_gate = sentence_gate
        self.kpts_uplink = kpts_uplink
        self._vad_state = "silence"  # VAD 句门状态机（句边界语义归 router）
        self._window_cv = threading.Condition(self._lock)  # 迁移窗口等待（wait 释放锁）
        # asr 运行态：句首绑定引擎（句边界生效语义）；初始档可能不在预装注册表
        # （app 只预装 ASR_CLIENT_TIER）→ 懒建补齐，否则 feed_audio/close 静默拿 None 引擎。
        asg0 = initial.assignments["asr"]
        if asg0.side == "client":
            be = self.asr_local.get(asg0.tier)
            if be is None:
                from client.backends_local.asr_local import LocalASRBackend
                be = LocalASRBackend(asg0.tier)
                self.asr_local[asg0.tier] = be
            self._asr_engine = be
        else:
            self._asr_engine = self.asr_remote
        # score 运行态
        self._score_remote_submit: Callable | None = None
        # 远端收句（asr=server）：VAD 收口即发 EOS，final 异步回流后补提交评分
        self._awaiting_final: dict[int, tuple[str, float]] = {}  # sid → (rid, ts)
        self._late_finals: list[tuple[int, str, str, float]] = []  # 回流 final → 评分提交队列

        # 句状态（client 单点分配，永不归零；sid 从 1 起，0 保留）
        self._sid = 0
        self._sid_open = False
        self._sid_first_partial_done = False  # 当前句首条 partial 是否已打点（每句一次）
        self._sid_final_text: dict[int, str] = {}
        self._score_pending_cfg: PlacementConfig | None = None

        # pose 迁移窗口状态
        self._pose_winner: str = initial.assignments["pose"].side  # "client"|"server"
        self._pose_pending_side: str | None = None
        self._pose_pending_tier: str | None = None
        self._pose_window_until: float | None = None
        self._pose_window_deadline: float | None = None
        self._pose_window_result: bool | None = None
        self._pose_new_first_ts: float | None = None

        self.faults: dict[str, int] = {"pose_window_timeout": 0, "subtitle_fork": 0,
                                       "score_timeout": 0}

    # ------------------------------------------------------------------ apply

    def apply(self, cfg: PlacementConfig) -> PlacementAck:
        with self._lock:
            if cfg.epoch <= self._epoch:
                return PlacementAck(epoch=self._epoch, ok=False,
                                    applied_ms={}, detail={"router": "epoch-regression"})
            self._epoch = cfg.epoch
            applied: dict[str, float] = {}
            detail: dict[str, str] = {}
            ok = True
            t_apply = time.perf_counter()
            try:
                applied["pose"], detail["pose"] = self._apply_pose(cfg)
                if detail["pose"] == DETAIL_ROLLED_BACK:
                    ok = False
            except Exception as e:  # noqa: BLE001
                log.exception("pose apply failed")
                applied["pose"], detail["pose"], ok = 0.0, f"error:{e}", False
            try:
                applied["asr"], detail["asr"] = self._apply_asr(cfg)
            except Exception as e:  # noqa: BLE001
                log.exception("asr apply failed")
                applied["asr"], detail["asr"], ok = 0.0, f"error:{e}", False
            if self._differs("score", cfg):
                self._score_pending_cfg = cfg
                detail["score"] = DETAIL_SENTENCE_BOUNDARY
            else:
                detail["score"] = DETAIL_SKIPPED
            applied["score"] = 0.0
            self.placement = cfg
            self._emit_status()
            wall_ms = (time.perf_counter() - t_apply) * 1000
            log.info("apply epoch=%s ok=%s %.0fms detail=%s", cfg.epoch, ok, wall_ms, detail)
            return PlacementAck(epoch=cfg.epoch, ok=ok, applied_ms=applied, detail=detail)

    def _emit_status(self) -> None:
        if self.on_status is not None:
            try:
                self.on_status(self.snapshot())
            except Exception:  # noqa: BLE001
                pass

    def _differs(self, branch: str, cfg: PlacementConfig) -> bool:
        cur = self.placement.assignments[branch]
        new = cfg.assignments[branch]
        return (cur.side, cur.tier, str(cur.params)) != (new.side, new.tier, str(new.params))

    # pose -------------------------------------------------------------------

    def _apply_pose(self, cfg: PlacementConfig) -> tuple[float, str]:
        cur = self.placement.assignments["pose"]
        new = cfg.assignments["pose"]
        if (cur.side, cur.tier, str(cur.params)) == (new.side, new.tier, str(new.params)):
            return 0.0, DETAIL_SKIPPED
        t0 = time.perf_counter()
        if new.side == cur.side:
            self._pose_switch_tier(new)
            return (time.perf_counter() - t0) * 1000, DETAIL_RETIRED
        return self._apply_pose_cross(cur, new)

    def _pose_switch_tier(self, asg: Any) -> None:
        if asg.side == "client":
            be = self.pose_local.get(asg.tier)
            if be is None:
                from client.backends_local.pose_local import LocalPoseBackend
                be = LocalPoseBackend(asg.tier)
                self.pose_local[asg.tier] = be
        else:
            be = self.pose_remote
            if be is not None:
                be.tier = asg.tier
        self._pose_winner = asg.side

    def _apply_pose_cross(self, cur: Any, new: Any) -> tuple[float, str]:
        """跨端迁移：0x13 EMA 迁移 + 双跑开窗；阻塞至胜者已定或 800ms 硬上限回滚。"""
        now = self.clock.now_ms()
        self._pose_window_until = now + CROSSFADE_WINDOW_MS
        self._pose_window_deadline = now + CROSSFADE_HARD_CAP_MS
        self._pose_new_first_ts = None
        self._pose_window_result = None
        self._pose_pending_side = new.side
        self._pose_pending_tier = new.tier
        if self.crossfade is not None:
            self.crossfade.reset()  # 上次窗口的 _t0/_closed 残留会让本次淡入失效
        # 准备新端 + EMA 状态迁移（两端对称：迁出侧播种新实例）
        if new.side == "server":
            if self.pose_remote is not None:
                self.pose_remote.tier = new.tier
            if self.sync_sender is not None and self.smoother is not None:
                self.sync_sender("server", self._epoch, 0.35)
        else:
            be = self.pose_local.get(new.tier)
            if be is None:
                from client.backends_local.pose_local import LocalPoseBackend
                be = LocalPoseBackend(new.tier)
                self.pose_local[new.tier] = be
            if self.sync_sender is not None and self.smoother is not None:
                self.sync_sender("client", self._epoch, 0.35)
        # 阻塞至胜者已定（feed_frame 在锁外并发驱动；cv.wait 释放锁让路）
        t0 = time.perf_counter()
        with self._window_cv:
            while self._pose_window_result is None and \
                    self.clock.now_ms() < self._pose_window_deadline:
                self._window_cv.wait(0.01)
        ms = (time.perf_counter() - t0) * 1000
        if self._pose_window_result is not True:
            # 窗口耗尽仍无 new 帧（含 feed 未运行的同线程场景）→ 判迁移失败，回滚胜者=old
            self._pose_pending_side = None
            self._pose_switch_tier(cur)
            self._pose_winner = cur.side
            self._pose_window_result = False
            self.faults["pose_window_timeout"] += 1
            return ms, DETAIL_ROLLED_BACK
        return ms, DETAIL_CROSSFADED

    def _pose_window_feed(self, src: str, kpts: Keypoints | None) -> np.ndarray | None:
        """迁移窗口双跑：new 端首帧延长 +150ms、收敛判定；返回该源渲染值（None=不上屏）。"""
        now = self.clock.now_ms()
        if self._pose_window_result is None:
            if src == self._pose_pending_side:
                if self._pose_new_first_ts is None:
                    self._pose_new_first_ts = now
                    self._pose_window_until = now + CROSSFADE_EXTEND_MS
                if now >= self._pose_window_until:
                    self._pose_window_result = True
                    self._pose_winner = self._pose_pending_side
                    self._pose_pending_side = None
                    self._loser_reset()
                    self._window_cv.notify_all()
            elif now >= self._pose_window_deadline:
                self._pose_window_result = False
                self._window_cv.notify_all()
        if kpts is None or kpts.pts is None:
            return None
        if self.crossfade is not None and self._pose_window_result is None:
            role = "new" if src == self._pose_pending_side else "old"
            return self.crossfade.push(role, kpts.pts, now, seq=kpts.frame_seq)
        if src == self._pose_winner and self.smoother is not None:
            return self.smoother.update(kpts.pts)
        return kpts.pts if src == self._pose_winner else None

    def _loser_reset(self) -> None:
        loser_side = "server" if self._pose_winner == "client" else "client"
        if loser_side == "client":
            for be in self.pose_local.values():
                try:
                    be.reset()
                except Exception:  # noqa: BLE001
                    pass

    # asr --------------------------------------------------------------------

    def _apply_asr(self, cfg: PlacementConfig) -> tuple[float, str]:
        cur = self.placement.assignments["asr"]
        new = cfg.assignments["asr"]
        if (cur.side, cur.tier) == (new.side, new.tier):
            return 0.0, DETAIL_SKIPPED
        t0 = time.perf_counter()
        cross = cur.side != new.side
        # 半切换：当前句强制收口（字幕锚定 commit），sentence_id++
        self._close_open_sentence(commit_anchor=True)
        if new.side == "client":
            be = self.asr_local.get(new.tier)
            if be is None:
                from client.backends_local.asr_local import LocalASRBackend
                be = LocalASRBackend(new.tier)
                self.asr_local[new.tier] = be
            self._asr_engine = be
        else:
            self._asr_engine = self.asr_remote
        detail = DETAIL_RESUBSCRIBED if cross else DETAIL_MODEL_SWAPPED
        return (time.perf_counter() - t0) * 1000, detail

    # score ------------------------------------------------------------------

    def _apply_score_at_boundary(self, cfg: PlacementConfig) -> None:
        asg = cfg.assignments["score"]
        if asg.side == "client":
            # 本机 laya（385ms/句）走 in-flight 异步通道：不阻塞音频泵；超时仍回落 rubric
            if asg.tier == SCORE_SERVER_TIER and self._score_client_async_submit is not None:
                if self.dispatcher is not None:
                    self.dispatcher.switch_remote(self._score_client_async_submit)
                return
            be = self.score_local.get(asg.tier)
            if be is None:
                from client.backends_local.score_local import LocalScoreBackend
                be = LocalScoreBackend(asg.tier)
                self.score_local[asg.tier] = be
            if self.dispatcher is not None:
                self.dispatcher.switch_local(be)
                self.dispatcher.switch_remote(None)
        else:
            if self.dispatcher is not None:
                self.dispatcher.switch_remote(self._score_remote_submit)

    # ------------------------------------------------------------------ fail_l3

    def fail_l3(self, origin_ts_ms: float | None = None) -> PlacementAck:
        """安全阀：内置 L3 全本地。epoch'=valve_epoch(epoch)（schema 单点公式）。"""
        with self._lock:
            epoch = valve_epoch(self._epoch)
            cfg = l3_failback_placement(
                epoch,
                origin_ts_ms=origin_ts_ms if origin_ts_ms is not None else self.clock.wall_ms(),
                pose_tier="c0")
            return self.apply(cfg)

    # ------------------------------------------------------------------ 数据面入口

    def feed_frame(self, f: Frame) -> None:
        """camera 线程 → 姿态支路。迁移窗口双跑：placement 侧 + pending 侧都估计。"""
        with self._lock:
            asg = self.placement.assignments["pose"]
            dual_side = self._pose_pending_side if self._pose_window_result is None else None
            dual_tier = self._pose_pending_tier
        # placement 侧先估并驱动迁移窗口/平滑
        kp = self._pose_estimate_side(asg.side, asg.tier, f)
        rendered: np.ndarray | None = None
        with self._lock:
            if kp is not None:
                if dual_side is not None:
                    out = self._pose_window_feed(asg.side, kp)
                else:
                    out = self.smoother.update(kp.pts) if self.smoother is not None else kp.pts
                if out is not None:
                    rendered = np.asarray(out, dtype=np.float32)
        # pending 侧双跑：迁移窗口内新旧两端都估计
        kp2: Keypoints | None = None
        if dual_side is not None and dual_side != asg.side:
            kp2 = self._pose_estimate_side(dual_side, dual_tier, f)
            if kp2 is not None:
                with self._lock:
                    out2 = self._pose_window_feed(dual_side, kp2)
                    if out2 is not None:
                        rendered = np.asarray(out2, dtype=np.float32)
        final_kp = (kp2 if (dual_side is not None and kp2 is not None) else kp)
        if final_kp is None or rendered is None:
            return
        out_kp = Keypoints(ts_ms=final_kp.ts_ms, frame_seq=final_kp.frame_seq, pts=rendered)
        if self.on_pose is not None:
            self.on_pose(out_kp, self._pose_winner)
        self._maybe_upload_local_kpts(out_kp)
        if self.action_rules is not None:
            try:
                events = self.action_rules.evaluate(out_kp.pts, f.ts_ms)
            except Exception:  # noqa: BLE001
                return
            for ev in events:
                if self.on_action is not None:
                    self.on_action(ev.code, ev.text, ev.ts_ms)

    def _pose_estimate_side(self, side: str, tier: str, f: Frame) -> Keypoints | None:
        try:
            if side == "client":
                be = self.pose_local.get(tier)
                return be.estimate(f) if be is not None else None
            return self.pose_remote.estimate(f) if self.pose_remote is not None else None
        except Exception:  # noqa: BLE001 - 桩超时/解码失败不中断采集
            log.exception("pose estimate failed")
            return None

    def on_audio_chunk(self, c: AudioChunk) -> None:
        """audio-pump 线程 → VAD 句门 + 语音支路（句边界语义归 router，
        app 只喂 chunk）。状态机与 app 版逐行等价（close 块仍按 speech 喂）。"""
        if self.sentence_gate is None:
            self.sentence_gate = _build_sentence_gate()
        ev = self.sentence_gate.feed(c)
        if ev is not None and ev.kind == "open":
            self._vad_state = "speech"
            self.on_sentence_open()
        self.feed_audio(c, self._vad_state)
        if ev is not None and ev.kind == "close":
            self._vad_state = "silence"
            self.on_sentence_close()

    def _maybe_upload_local_kpts(self, kp: Keypoints) -> None:
        """L2 语义：本地姿态档关键点上行（c0 本地渲染不上行；对账/遥测消费）。
        router 已知 placement/tier，故上行策略在此判定，app 只保留传输。"""
        if self.kpts_uplink is None:
            return
        try:
            asg = self.placement.assignments["pose"]
            if asg.side == "client" and asg.tier != "c0":
                be = self.pose_local.get(asg.tier)
                self.kpts_uplink(kp, asg.tier, float(getattr(be, "last_infer_ms", 0.0)))
        except Exception:  # noqa: BLE001 - 上行对账链路故障不阻断姿态主路
            pass


    def feed_audio(self, c: AudioChunk, vad: str) -> list[Transcription]:
        """mic 线程 → 语音支路；返回显示层筛后的增量（已过锚定）。"""
        asg = self.placement.assignments["asr"]
        outs: list[Transcription] = []
        try:
            if asg.side == "client":
                be = self._asr_engine or self.asr_local.get(asg.tier)
                if be is not None:
                    t0 = prof.now_ms()
                    outs = be.transcribe(c)
                    # fault.asr_decode_ms 口径：单音频块（含 PCM/Opus 解码与引擎转写）耗时
                    prof.emit("fault.asr_decode_ms", prof.now_ms() - t0)
            else:
                be = self.asr_remote
                if be is not None:
                    be.vad_state = vad
                    t0 = prof.now_ms()
                    outs = be.transcribe(c)
                    # fault.asr_decode_ms 口径：远端桩逐块提交（同口径对齐本地）
                    prof.emit("fault.asr_decode_ms", prof.now_ms() - t0)
        except Exception:  # noqa: BLE001
            log.exception("asr feed failed")
            return []
        for t in outs:
            if t.final:
                with self._lock:  # feed_audio 不持锁；远端收句的 final 回流 → 补提交队列
                    rid_ts = self._awaiting_final.pop(t.sentence_id, None)
                if rid_ts is not None:
                    self._late_finals.append((t.sentence_id, t.text, rid_ts[0], rid_ts[1]))
        return self._emit_transcripts(outs)

    def _emit_transcripts(self, outs: list[Transcription]) -> list[Transcription]:
        shown: list[Transcription] = []
        for t in outs:
            sid = self._sid if self._sid_open else t.sentence_id
            # 引擎内部 sid 与全局 sid 无关——显示层以 router 单点 sid 为准
            t = Transcription(text=t.text, final=t.final, sentence_id=sid, ts_ms=t.ts_ms)
            if t.final:
                self._sid_final_text[sid] = t.text
            text = self.anchor.display(t.sentence_id, t.text, t.final)
            if text is None:
                continue
            shown.append(Transcription(text=text, final=t.final,
                                       sentence_id=t.sentence_id, ts_ms=t.ts_ms))
            # fault.asr_first_partial_ms 口径：VAD 开句(_sid_open_ms)→首条 partial 到达
            # UI 交付点（on_subtitle 前）；每句只记首条，钟为 router 本地 MonoClock
            if (not t.final and self._sid_open and not self._sid_first_partial_done):
                self._sid_first_partial_done = True
                prof.emit("fault.asr_first_partial_ms",
                          self.clock.now_ms() - self._sid_open_ms)
            if self.on_subtitle is not None:
                self.on_subtitle(t.sentence_id, text, t.final, t.ts_ms)
        if self.anchor.fork_count:
            self.faults["subtitle_fork"] = self.anchor.fork_count
        return shown

    # 句生命周期 ----------------------------------------------------------------

    def on_sentence_open(self) -> int:
        with self._lock:
            if self._sid_open:
                return self._sid
            self._sid += 1
            self._sid_open = True
            self._sid_open_ms = self.clock.now_ms()
            self._sid_first_partial_done = False  # 新句重新等待首条 partial
            asg = self.placement.assignments["asr"]
            if asg.side == "client":
                self._asr_engine = self._asr_engine or self.asr_local.get(asg.tier)
                be = self._asr_engine
            else:
                be = self.asr_remote  # 桩 open_sentence 经 sid_provider 取全局 sid
            if be is not None and hasattr(be, "open_sentence"):
                be.open_sentence()
            return self._sid

    def on_sentence_close(self) -> str:
        """VAD 收口：收口 ASR（拿 final 并上屏）→ 评分提交 → score 句边界切换生效。"""
        with self._lock:
            sid = self._sid
            asg = self.placement.assignments["asr"]
            text = self._close_open_sentence(commit_anchor=False, emit_final=True)
            rid = self._rubric_provider()
            ts = self.clock.now_ms()
            score_cfg = self._score_pending_cfg
            self._score_pending_cfg = None
            remote_deferred = asg.side == "server" and not text
            if remote_deferred:
                # 远端 EOS 已发、final 异步回流：挂起待补提交，不按空文本丢评分
                self._awaiting_final[sid] = (rid, ts)
        # 锁外提交评分：本机 laya ~385ms/句，不得持锁阻塞 pose feed_frame（30fps 共享此锁）
        if self.dispatcher is not None and not remote_deferred:
            # 短句/dedup 判定统一由 dispatcher 负责（skipped/dedup 计数在内）
            self.dispatcher.on_sentence_close(sid, text, rid, ts)
        if score_cfg is not None:
            self._apply_score_at_boundary(score_cfg)
        return text

    def _close_open_sentence(self, *, commit_anchor: bool, emit_final: bool = False) -> str:
        """收口当前句；commit_anchor=True 为切换瞬间半切换——旧端 partial 固化为锚防回跳，final 不上屏；False 为普通 VAD 收口 final 直通。"""
        text = ""
        if not self._sid_open:
            return text
        sid = self._sid
        asg = self.placement.assignments["asr"]
        try:
            be = (self._asr_engine or self.asr_local.get(asg.tier)) if asg.side == "client" \
                else self.asr_remote
            if be is not None and hasattr(be, "close_sentence"):
                final = be.close_sentence()
                if final is not None and final.text:
                    text = final.text
        except Exception:  # noqa: BLE001
            log.exception("close_sentence failed")
        if commit_anchor:
            self.anchor.commit(self._sid_final_text.get(sid) or text)
        elif emit_final and text:
            self._emit_transcripts([Transcription(text=text, final=True, sentence_id=sid,
                                                  ts_ms=self.clock.now_ms())])
        self._sid_open = False
        return text

    # 评分结果回流 ---------------------------------------------------------------

    def poll_score(self, timeout_s: float = 0.0) -> list[ScoreResult]:
        if self.dispatcher is None:
            return []
        with self._lock:
            late = self._late_finals
            self._late_finals = []
        for sid, text, rid, ts in late:  # 远端收句的 final 回流补提交（锁外，laya 异步）
            self.dispatcher.on_sentence_close(sid, text, rid, ts)
        results = self.dispatcher.poll(timeout_s)
        for r in results:
            if self.on_score is not None:
                self.on_score(r)
        return results

    # 链路下行 -------------------------------------------------------------------

    def on_link_message(self, env: Any) -> None:
        """link.on_message 出口：POSE_SYNC(to=client) 播种本地平滑器。"""
        if getattr(env, "type", None) == 0x13 and env.meta.get("to") == "client":
            if self.smoother is not None and len(env.payload) == 33 * 4 * 4:
                pts = np.frombuffer(env.payload, dtype="<f4").reshape(33, 4).astype(np.float32)
                self.smoother.state = pts.copy()
                self.smoother.alpha = float(env.meta.get("alpha", 0.35))

    def configure_score_remote(self, remote_submit: Callable | None) -> None:
        self._score_remote_submit = remote_submit

    # 观测 -----------------------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "epoch": self._epoch,
            "branches": {b: {"backend": a.side, "tier": a.tier}
                         for b, a in self.placement.assignments.items()},
            "pose_winner": self._pose_winner,
            "sid": self._sid,
            "faults": dict(self.faults),
        }
