"""client 进程装配根（组合根）：采集→BranchRouter←:9000；控制平面 TelemetryClient/EventRules/DecisionFSM/Executor/SafetyValve(:9300/:9301)；UI :8800。
线程约定（关键缝）：FSM patch 全部串行于 FSM 线程（placement/epoch 正确性依赖）；主 loop 跑遥测/控制/UI，采集与音频泵各一线程。"""

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import threading
import time
import zlib
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import cv2
import numpy as np

from common.backends.types import ScoreResult
from common.codec.jpeg import decode_jpeg, encode_jpeg
from common.codec.keypoints import pack_keypoints
from common.costmodel.params import load_params
from common.costmodel.solver import solve_min_cut
from common.engines.score_engine import RuleBackend
from common.ratelimit import TokenBucket, assert_media_only
from common.backends.types import Frame
from common.schema.messages import MsgType
from common.schema.placement import PlacementConfig
from common.telemetry import Ewma, RateWindow
from common.util.clock import MonoClock
from common.util.config import load_toml, resolve_repo_path
from common.util.logging import get_logger

from client.backends_local.asr_local import LocalASRBackend
from client.backends_local.pose_local import LocalPoseBackend
from client.backends_local.score_local import LocalScoreBackend
from client.backends_remote.stubs import RemoteASRBackend, RemotePoseBackend, RemoteScoreBackend
from client.capture.camera import CameraWorker
from client.capture.mic import MicWorker
from client.control.control_link import ControlLink
from client.control.decider import DecisionConfig, DecisionFSM
from client.control.events import EventRules, Thresholds
from client.control.executor import (
    ExecutorConfig, PlacementExecutor, SafetyValve, ack_to_fsm,
)
from client.control.monitor import SignalHub
from client.control.rule_shell import (
    ASR_CLIENT_TIER, ASR_SERVER_TIER, SCORE_CLIENT_TIER, SCORE_SERVER_TIER,
)
from client.data.link import DataPlaneLink
from client.monitor.backend_hooks import MonitoredBackend
from client.monitor.collectors import BacklogSampler, HostStats
from client.monitor.profiler import prof
from client.monitor.probe_sender import ProbeConfig, ProbeSender
from client.monitor.reporter import TelemetryClient
from client.router.action_rules import ActionRules
from client.router.branch_router import BranchRouter
from client.router.follow_up import FollowUpAdvisor
from client.router.pose_smoothing import CrossfadeBuffer, EmaSmoother
from client.router.question_bank import QuestionBank
from client.router.sentence_dispatcher import SentenceDispatcher
from client.router.turn_manager import TurnManager
from client.ui.server import KIND_SKELETON, KIND_THUMBNAIL, UiEventBus, UIServer

log = get_logger("client.app")

# 双流解耦单点：推理/上行流默认 640×480；预览分辨率由 [camera] 决定，档位 params.preset 可覆盖
FEED_PRESET_DEFAULT = (640, 480)


@dataclass
class ClientConfig:
    session_label: str
    camera: dict = field(default_factory=dict)
    mic: dict = field(default_factory=dict)
    link: dict = field(default_factory=dict)
    ui: dict = field(default_factory=dict)
    placement: dict = field(default_factory=dict)
    control_url: str = "ws://127.0.0.1:9300"
    telemetry_url: str = "ws://127.0.0.1:9301"
    probe_max_burst_bytes: int = 131072
    decision: DecisionConfig = field(default_factory=DecisionConfig)


def load_client_config(path: str) -> ClientConfig:
    """client_loopback.toml / client_weak.toml → ClientConfig（[control] 表 =
    DecisionConfig/Thresholds 键名直映射 + control_url/telemetry_url/probe 键）。"""
    raw = load_toml(resolve_repo_path(path))
    from client.scene import apply_scene_env  # 场景注入（MOCKINTERV_SCENE），配置加载区最小改动
    raw = apply_scene_env(raw)
    client = raw.get("client", {})
    control = dict(raw.get("control", {}))
    thresholds = Thresholds(**control.pop("thresholds", {}))
    dkw = {k: control[k] for k in DecisionConfig.model_fields
           if k != "thresholds" and k in control}
    return ClientConfig(
        session_label=str(client.get("session_label", "client")),
        camera=dict(raw.get("camera", {})),
        mic=dict(raw.get("mic", {})),
        link=dict(raw.get("link", {})),
        ui=dict(raw.get("ui", {})),
        placement=dict(raw.get("placement", {})),
        control_url=str(control.get("control_url", "ws://127.0.0.1:9300")),
        telemetry_url=str(control.get("telemetry_url", "ws://127.0.0.1:9301")),
        probe_max_burst_bytes=int(control.get("probe_max_burst_bytes", 131072)),
        decision=DecisionConfig(thresholds=thresholds, **dkw),
    )


_PROBE_FRAME_BYTES = 17408  # 探测帧 16KB+信封开销：令牌桶容量低于它则探测帧永远无法取到令牌


class _LinkShaper:
    """INJECT_WEAK_NET 执行体 → DataPlaneLink 令牌桶适配（set_profile/clear 签名）。
    回环链路只落实速率档；latency/jitter/loss 不支持，计数在 stats。"""

    def __init__(self, link: DataPlaneLink) -> None:
        self._link = link
        self.stats = {"unsupported_ignored": 0}

    def set_profile(self, rate_mbps: float | None = None, latency_ms: float = 0.0,
                    jitter_ms: float = 0.0, loss_pct: float = 0.0, **_: object) -> None:
        if latency_ms > 0 or jitter_ms > 0 or loss_pct > 0:
            self.stats["unsupported_ignored"] += 1
        if rate_mbps is not None and rate_mbps > 0:
            # 运行时守卫（铁律）：限速只许挂数据面 :9000；URL 无显式端口视为非 9000，拒绝。
            _port = urlsplit(self._link.url).port
            assert_media_only(_port if _port is not None else 0)
            # 容量取"50ms×速率"与探测帧长的较大者：桶小于帧时探测帧取令牌必抛错，
            # 发送循环崩溃重连、探测全灭，带宽读数冻结在注入前的旧值
            burst = max(rate_mbps * 1e6 / 8.0 * 0.05, _PROBE_FRAME_BYTES)
            if self._link.bucket is None:
                self._link.bucket = TokenBucket(rate_mbps * 1e6, burst_bytes=burst)
            else:
                self._link.bucket.set_rate(rate_mbps * 1e6, burst_bytes=burst)
        else:
            self.clear()

    def clear(self) -> None:
        self._link.bucket = None


class ClientApp:
    """装配根。用法：``asyncio.run(ClientApp(load_client_config(path)).run())``。"""

    def __init__(self, cfg: ClientConfig) -> None:
        self.cfg = cfg
        self.clock = MonoClock()
        dec = cfg.decision
        label = cfg.session_label
        self.fsm: DecisionFSM | None = None
        self._router_cell: list[BranchRouter] = []
        self._params = load_params()
        self._initial = PlacementConfig.model_validate(cfg.placement)
        self._bus = UiEventBus()
        self._link_state = "down"
        self._cam_preset = (int(cfg.camera.get("width", 640)),
                            int(cfg.camera.get("height", 480)),
                            int(cfg.camera.get("fps", 30)))
        self._jpeg_quality = int(cfg.camera.get("jpeg_quality", 70))
        # 双流解耦：相机设备恒按配置采集（预览清晰度与档位无关）；推理流不跟随相机分辨率，
        # 否则远程档上行带宽随预览清晰度静默翻倍
        self._pose_feed_preset = (*FEED_PRESET_DEFAULT, self._cam_preset[2])
        self._pose_feed_remote = False
        self._thread_stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._tasks: list[asyncio.Task] = []
        self._patch_q: queue.Queue[PlacementConfig] = queue.Queue()

        # ---- 监测/遥测（先于决策器：FSM 依赖 hub；placement_provider 延迟绑 fsm）----
        self.hub = SignalHub(
            heartbeat_timeout_s=dec.heartbeat_timeout_s,
            placement_provider=lambda: self.fsm.placement if self.fsm else None,
            clock=self.clock,
            thresholds=dec.thresholds)  # laya streak 阈值同源（与 EventRules 同一实例）
        self._rules = EventRules(dec.thresholds, tier_provider=self._current_tier)
        self.telemetry = TelemetryClient(
            cfg.telemetry_url, "client", session_id=label, clock=self.clock,
            on_event=self.hub.on_telemetry,    # server 侧信号经 :9301 下行回灌
            local_sink=self.hub.on_telemetry,  # client 本地信号直喂
        )
        self.hub.attach_emitter(self.telemetry.emit)
        prof.setup(self.telemetry.emit)  # 基线打点缝：MOCKINTERV_PROFILE=1 才真正注入

        # ---- 数据面链路（on_message 延迟绑 router）----
        uplink_mbps = float(cfg.link.get("uplink_bucket_mbps", 0.0) or 0.0)
        session_num = zlib.crc32(label.encode("utf-8")) & 0xFFFFFFFF or 1
        self.link = DataPlaneLink(
            str(cfg.link.get("url", "ws://127.0.0.1:9000/ws")), session_num,
            clock=self.clock,
            bucket=TokenBucket(uplink_mbps * 1e6) if uplink_mbps > 0 else None,
            audio_codec=str(cfg.link.get("audio_codec", "opus-24k")),
            applied_epoch_provider=lambda: self.executor.epoch if self.executor else 0,
            on_message=lambda env: self.router.on_link_message(env) if self.router else None,
            on_status=self._on_link_status,
        )

        # ---- 三支路后端（本地预置 c1/zipformer/rubric 并挂计时遥测；其余懒建）----
        self.pose_remote = RemotePoseBackend("c2", self.link)
        self.asr_remote = RemoteASRBackend(
            ASR_SERVER_TIER, self.link,
            sid_provider=lambda: self._router_cell[0].on_sentence_open())
        self.score_remote = RemoteScoreBackend(
            SCORE_SERVER_TIER, self.link,
            epoch_provider=lambda: self.executor.epoch if self.executor else 0)
        pose_local = {"c1": MonitoredBackend(LocalPoseBackend("c1"), "pose", "client",
                                             self.telemetry),
                      # c0 预注册（带监控）：过载降档到 c0 时若走 router 懒建会绕过
                      # MonitoredBackend → 姿态遥测全程为零（2026-10-22 实测教训）
                      "c0": MonitoredBackend(LocalPoseBackend("c0"), "pose", "client",
                                             self.telemetry)}
        asr_local = {ASR_CLIENT_TIER: MonitoredBackend(
            LocalASRBackend(ASR_CLIENT_TIER), "asr", "client", self.telemetry)}
        score_local = {SCORE_CLIENT_TIER: MonitoredBackend(
            LocalScoreBackend(SCORE_CLIENT_TIER), "score", "client", self.telemetry)}
        try:
            # laya 预注册：L3 档评分走本机 laya（385ms/句），启动 preload 付清 ~9s 冷加载，
            # 避免换档瞬间卡顿；与 c0 预注册同因（懒建会绕过监控壳）
            score_local[SCORE_SERVER_TIER] = MonitoredBackend(
                LocalScoreBackend(SCORE_SERVER_TIER), "score", "client", self.telemetry)
        except Exception as e:  # noqa: BLE001
            # 无 laya 模型/包的机器（离线新 clone 等）：降级注册 rubric，保证 client 可启动
            log.warning("laya 本地引擎不可用，L3 评分回退 rubric：%s: %s", type(e).__name__, e)
            score_local[SCORE_SERVER_TIER] = score_local[SCORE_CLIENT_TIER]

        # 远端评分提交适配：RemoteScoreBackend future → (ScoreResult, infer_ms)，
        # SentenceDispatcher 契约要纯 ScoreResult（盖章 dataclasses.replace）→ 解包转发
        dispatcher = SentenceDispatcher(
            local=score_local[SCORE_SERVER_TIER],
            fallback=RuleBackend(),
            remote_submit=self._make_remote_submit(),
            on_result=self._on_score,
        )

        # ---- 出题与追问：题库轮换单点 + 评分驱动三档话术（出题与评分永远同题） ----
        self.questions = QuestionBank(resolve_repo_path("configs/rubrics/civil_v1.json"))
        self.advisor = FollowUpAdvisor()
        self.turn = TurnManager()  # 自动切题：结束语词表直切 + 答后静音 30s

        # ---- BranchRouter ----
        # 本机 laya 异步提交缝：L3 时评分经 1 线程执行器 in-flight 结算，不阻塞音频泵
        self._score_exec = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="score-local")
        laya_be = score_local[SCORE_SERVER_TIER]

        def _local_laya_submit(sentence_id: int, text: str, rubric_id: str):
            return self._score_exec.submit(laya_be.score, text, rubric_id)

        self.router = BranchRouter(
            self._initial, clock=self.clock,
            pose_local=pose_local, pose_remote=self.pose_remote,
            asr_local=asr_local, asr_remote=self.asr_remote,
            score_local=score_local, score_remote=self.score_remote,
            smoother=EmaSmoother(0.35), crossfade=CrossfadeBuffer(300.0, 40.0),
            action_rules=ActionRules(), dispatcher=dispatcher,
            sync_sender=self._send_pose_sync,
            rubric_provider=self.questions.rubric_id,
            score_client_async_submit=_local_laya_submit,
            on_subtitle=self._on_subtitle, on_pose=self._on_pose,
            on_action=self._on_action,
            on_status=lambda _snap: self._publish_placement(),
            kpts_uplink=self._send_kpts_up,  # 上行策略在 router，传输留在 app
        )
        self._router_cell.append(self.router)
        # score 句边界切换的远端提交
        self.router.configure_score_remote(self._make_remote_submit())

        # ---- 控制平面（监测→决策→执行）：决策器驻 client 进程 + 执行器 + 安全阀 + 控制链路 ----
        # patch 走队列：FSM 线程同 tick 应用 + on_ack（emit 内同步回调会被随后的 _enter(SWITCHING) 覆盖）
        self.fsm = DecisionFSM(
            self.hub, self._rules,
            solve=lambda snap: solve_min_cut(snap, self._params),
            emit_patch=self._queue_patch,
            cfg=dec, emit_event=self.telemetry.emit, clock=self.clock)
        # FSM 初始态 = 配置初始 placement（epoch 单调基线）
        self.fsm.placement = self._initial
        self.fsm.epoch = self._initial.epoch

        self.executor = PlacementExecutor(
            self.router, self.telemetry,
            ExecutorConfig(heartbeat_timeout_s=dec.heartbeat_timeout_s),
            shaper=_LinkShaper(self.link), clock=self.clock,
            restrictions_provider=self._rules.restrictions)  # 装配期注入限制位，不走 monkey-patch
        self.executor.adopt(self._initial)
        # NEXT_QUESTION（题库轮换）落地回调：控制台/热键命令经 :9300 中继到此
        self.executor.next_question_handler = self._on_next_question
        # 安全阀生效 → FSM epoch/placement 同步（生产唯一接线点）；loop 线程单属性赋值 GIL 原子。
        self.executor.on_valve_applied = self.fsm.on_valve_applied
        # 装配缝：执行器复检是命令合法性守卫而非决策重跑；回环 bw 恒回退 passive 低速率，
        # 喂真实 hub 快照会误判 BUDGET/ARBIT → nack 风暴。勿换用：self.executor._snapshot_stub = self.hub.snapshot
        self.valve = SafetyValve(self.executor, timeout_s=dec.heartbeat_timeout_s,
                                 clock=self.clock)

        self.clink = ControlLink(cfg.control_url, label, fsm=self.fsm, hub=self.hub,
                                 valve=self.valve, executor=self.executor,
                                 clock=self.clock)

        # ---- 监测器其余件 ----
        # burst 上限可配：回环短 burst 会被保护丢弃，加大后经链路 drain 展宽，测得真实吞吐下界
        self.probe = ProbeSender(self.link, self.telemetry,
                                 ProbeConfig(max_burst_bytes=cfg.probe_max_burst_bytes))
        self.sampler = BacklogSampler(self.link.queue_depth, self.telemetry, side="client")
        self.hoststats = HostStats(self.telemetry, period_s=2.0, clock=self.clock)

        # ---- 采集 ----
        self.camera = CameraWorker(cfg.camera, self.clock)
        self.mic = MicWorker(cfg.mic, self.clock)

    def _current_tier(self) -> str:
        if self.fsm is None or self.fsm.placement.tier is None:
            return "L0"
        return self.fsm.placement.tier

    # ------------------------------------------------------------------ FSM 线程

    def _fsm_main(self) -> None:
        tick = self.cfg.decision.tick_ms / 1000.0
        while not self._thread_stop.is_set():
            self._drain_commands()   # FORCE/SET → on_command（内部再入 patch 队列）
            self._drain_patches()
            try:
                self.fsm.step()      # 周期/事件评估 → _emit_patch 只入队
            except Exception:  # noqa: BLE001
                log.exception("fsm step failed")
            self._drain_patches()    # 同 tick 应用 + on_ack（SWITCHING→COOLDOWN）
            self._thread_stop.wait(tick)

    def _queue_patch(self, cfg: PlacementConfig) -> None:
        """FSM emit_patch_fn：只入队（应用在 FSM 线程 _drain_patches 内串行完成）。"""
        self._patch_q.put(cfg)

    def _drain_patches(self) -> None:
        while True:
            try:
                cfg = self._patch_q.get_nowait()
            except queue.Empty:
                return
            try:
                self._apply_patch(cfg)
            except Exception:  # noqa: BLE001
                log.exception("patch apply failed (epoch=%s)", cfg.epoch)

    def _drain_commands(self) -> None:
        while True:
            try:
                msg, fut = self.clink.command_q.get_nowait()
            except queue.Empty:
                return
            try:
                r = self.fsm.on_command(msg["cmd"], msg["payload"])
                ok = bool(r.get("ok"))
                fut.set_result({"resp": "ack" if ok else "nack",
                                "epoch": r.get("epoch", self.fsm.epoch),
                                "payload": {k: v for k, v in r.items() if k != "ok"}})
            except Exception as e:  # noqa: BLE001
                fut.set_result({"resp": "nack", "payload": {"err": f"{type(e).__name__}: {e}"}})

    # ------------------------------------------------------------------ 泵线程

    def _downscale_for_feed(self, f: Frame, w: int, h: int) -> Frame:
        """双流缝：推理流按档位 preset 缩放（预览缩略图始终原图）；同尺寸原帧直通零开销。"""
        if (f.width, f.height) == (w, h):
            return f
        small = cv2.resize(decode_jpeg(f.jpeg), (w, h), interpolation=cv2.INTER_AREA)
        return Frame(ts_ms=f.ts_ms, frame_seq=f.frame_seq,
                     jpeg=encode_jpeg(small, quality=self._jpeg_quality),
                     width=w, height=h)

    def _pose_main(self) -> None:
        last_thumb: tuple[int, float] | None = None  # (frame_seq, monotonic)；≈10fps 节流
        last_fed_seq: int | None = None  # 同一帧不重复推理/上行（read_latest 只取最新不弹窗）
        last_feed_t = 0.0  # 推理流按档位 fps 节流（预览不受限）
        fps_win = RateWindow(window_s=1.0, cap=240)
        fps_ewma = Ewma(0.2)
        last_fps_emit = 0.0
        while not self._thread_stop.is_set():
            try:
                f = self.camera.read_latest()
                if f is not None and f.frame_seq != last_fed_seq:
                    last_fed_seq = f.frame_seq
                    now = time.perf_counter()
                    if last_thumb is None or (
                        f.frame_seq != last_thumb[0] and now - last_thumb[1] >= 0.1
                    ):
                        # 0x02 缩略图：真实摄像头画面 → 面试者 UI #thumb 图层（骨架叠加其上）；
                        # 始终原生分辨率，不随档位降级
                        self._bus.publish_binary(KIND_THUMBNAIL, f.jpeg)
                        last_thumb = (f.frame_seq, now)
                    fw, fh, ffps = self._pose_feed_preset
                    if last_feed_t == 0.0 or now - last_feed_t >= 1.0 / max(1, ffps):
                        last_fed_seq = f.frame_seq
                        last_feed_t = now
                        self.router.feed_frame(self._downscale_for_feed(f, fw, fh))
                        if self._pose_feed_remote:
                            # 远端档推理不在本机、监控壳不发 fps：由喂帧路径上报帧率供瓦片显示
                            fps_win.push(1.0, now)
                            if last_fps_emit == 0.0 or now * 1000.0 - last_fps_emit >= 1000.0:
                                fps = len(fps_win.values(now))
                                fps_ewma.update(float(fps))
                                self.telemetry.emit("pose.fps", {
                                    "fps": fps, "ewma_fps": round(fps_ewma.value, 3),
                                }, branch="pose")
                                last_fps_emit = now * 1000.0
            except Exception:  # noqa: BLE001
                log.exception("pose feed failed")

    def _audio_main(self) -> None:
        while not self._thread_stop.is_set():
            chunk = self.mic.read()
            if chunk is None:
                self._thread_stop.wait(0.005)
                continue
            # VAD 句门/句边界状态机归 router（on_audio_chunk），app 只喂 chunk
            self.router.on_audio_chunk(chunk)
            self.router.poll_score(0)

    # ------------------------------------------------------------------ 主 run

    async def run(self) -> None:
        stop = asyncio.Event()
        # 必须先于 link.start() 绑定主 loop：否则惰性绑定被数据面线程首次 publish 钉死到
        # link 线程 loop，退避重连期间字幕/骨架全停
        self._bus.bind()
        self.link.start()
        self.camera.start()
        self.mic.start()
        for target, name in ((self._fsm_main, "fsm"), (self._pose_main, "pose-pump"),
                             (self._audio_main, "audio-pump")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

        self.valve.start()
        self._tasks = [
            asyncio.create_task(self.telemetry.run(), name="telemetry"),
            asyncio.create_task(self.clink.run(), name="control-link"),
            asyncio.create_task(self.probe.run(), name="probe"),
            asyncio.create_task(self.sampler.run(), name="backlog"),
            asyncio.create_task(self.hoststats.run(), name="hoststats"),
            asyncio.create_task(self._metric_ticker(), name="metrics"),
        ]
        ui = UIServer(self._bus, host=str(self.cfg.ui.get("host", "127.0.0.1")),
                      port=int(self.cfg.ui.get("port", 8800)))
        await ui.serve()
        _asg = self._initial.assignments
        log.info("client up: ui=http://127.0.0.1:%d/ link=%s control=%s telemetry=%s "
                 "initial=%s epoch=%s", ui.port, self.cfg.link.get("url"),
                 self.cfg.control_url, self.cfg.telemetry_url,
                 self._initial.tier, self._initial.epoch)
        log.info("模型归属初值: pose=%s/%s asr=%s/%s score=%s/%s（执行真相=此行，前端徽章与日志一致）",
                 _asg["pose"].side, _asg["pose"].tier, _asg["asr"].side, _asg["asr"].tier,
                 _asg["score"].side, _asg["score"].tier)
        self._publish_placement()
        self._publish_status()
        self._publish_question()
        try:
            await stop.wait()
        finally:
            self._shutdown(ui)

    async def _metric_ticker(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            # 探测自适应回灌：hub 的 bw 估计 → ProbeSender 突发尺寸（自适应闭环）
            bw = self.hub.bw_effective()
            if bw is not None:
                self.probe.bw_est_mbps = bw
            rtf, _p95 = self.hub.rtf()
            laya_ms, _over, _under = self.hub.laya()
            fps = self.hub.fps()
            self._bus.publish({"type": "metric",
                               "pose_fps": round(fps, 2) if fps is not None else None,
                               "asr_rtf": round(rtf, 3) if rtf is not None else None,
                               "score_infer_ms": round(laya_ms, 1) if laya_ms is not None else None})
            self._publish_placement()  # 迟连接的页面也能拿到当前档位（幂等小事件）
            self._publish_question()  # 同上：题目条常驻状态，迟开页面也能看到当前题
            if self.turn.tick(self.clock.now_ms()):
                self._auto_advance()  # 答后静音超时：自动切下一题

    def _shutdown(self, ui: UIServer) -> None:
        log.info("client shutting down")
        self._thread_stop.set()
        self._score_exec.shutdown(wait=False)
        for t in self._tasks:
            t.cancel()
        self.camera.stop()
        self.mic.stop()
        for t in self._threads:
            t.join(timeout=2.0)
        self.link.close()

    # ------------------------------------------------------------------ 执行器包装

    def _make_remote_submit(self):
        """RemoteScoreBackend.submit 适配：future 结果 (ScoreResult, infer_ms) →
        解包为纯 ScoreResult（SentenceDispatcher 盖章契约）。"""
        def submit(sentence_id: int, text: str, rubric_id: str):
            inner = self.score_remote.submit(sentence_id, text, rubric_id)
            out: concurrent.futures.Future = concurrent.futures.Future()

            def _unpack(f: concurrent.futures.Future) -> None:
                try:
                    result, _infer_ms = f.result()
                    out.set_result(result)
                except Exception as e:  # noqa: BLE001
                    out.set_exception(e)

            inner.add_done_callback(_unpack)
            return out

        return submit

    def _apply_patch(self, cfg: PlacementConfig) -> None:
        """FSM patch → 执行器（epoch 守卫/C1-C6 复检/router.apply/ACK 计时）
        → fsm.on_ack → placement 公告（:9300 → server applier）→ 相机预设联动。"""
        msg = {"epoch": cfg.epoch,
               "tier": cfg.tier,
               "patch": {b: a.model_dump() for b, a in cfg.assignments.items()},
               "reason": getattr(cfg.reason, "value", cfg.reason),
               "origin_ts_ms": cfg.origin_ts_ms}
        raw = self.executor.on_set_placement(msg)
        # 信封适配收拢为具名函数（实现 = executor.ack_to_fsm；wire 形状不变）
        ack = ack_to_fsm(raw)
        self.fsm.on_ack(ack)
        log.info("patch epoch=%s ok=%s err=%s applied_ms=%s detail=%s",
                 cfg.epoch, ack["ok"], ack["error"], ack["applied_ms"], ack["detail"])
        if ack["ok"] and self.executor.placement is not None:
            self.clink.send_placement(self.executor.placement.model_dump(mode="json"))
            self._sync_pose_feed_preset()
            # ack 采纳后 UI 公告=生效真相。router.apply 中途经 on_status 发的
            # 公告读的是采纳前 executor 态（落后一个 epoch），此处以采纳后值覆盖。
            self._publish_placement()

    def _sync_pose_feed_preset(self) -> None:
        """双流解耦：相机恒按配置采集；档位 preset 热更新推理流缩放/限帧，缺省回落 640×480。"""
        p = self.executor.placement
        if p is None:
            return
        params = p.assignments["pose"].params or {}
        w, h = FEED_PRESET_DEFAULT  # 无 preset 档位回落推理默认：上行带宽不随预览清晰度漂移
        f = self._cam_preset[2]
        preset = params.get("preset")
        if preset:
            try:
                pw, ph = str(preset).lower().split("x")
                w, h = int(pw), int(ph)
            except ValueError:
                pass
        if params.get("fps"):
            f = int(params["fps"])
        self._pose_feed_preset = (w, h, f)
        self._pose_feed_remote = p.assignments["pose"].side == "server"
        log.info("pose feed preset -> %dx%d@%d (%s)", w, h, f, p.assignments["pose"].side)

    # ------------------------------------------------------------------ 回调

    def _send_pose_sync(self, to: str, epoch: int, alpha: float) -> None:
        smoother = self.router.smoother
        state = getattr(smoother, "state", None)
        if state is None:
            return
        self.link.send(MsgType.POSE_SYNC, ref=0,
                       meta={"to": to, "epoch": int(epoch), "alpha": float(alpha)},
                       payload=np.ascontiguousarray(state, dtype="<f4").tobytes())

    def _on_subtitle(self, sid: int, text: str | None, final: bool, ts_ms: float) -> None:
        self._bus.publish({"type": "subtitle", "sentence_id": sid, "text": text,
                           "final": final, "ts_ms": ts_ms})
        # ts_ms 是 ASR 引擎的钟（远端档=服务器钟），不能与本机计时器相减——就地盖本机钟
        if final and text and self.turn.on_sentence(text, self.clock.now_ms()):
            self._auto_advance()  # 结束语词表命中：直接切下一题

    def _on_pose(self, kp, side: str) -> None:
        t0 = prof.now_ms()  # 打点钟（未启用时恒 0，零开销）
        self._bus.publish_binary(KIND_SKELETON,
                                 np.ascontiguousarray(kp.pts, dtype="<f4").tobytes())
        # fault.ui_render_ms 口径：UI 层单次骨架发布（序列化+广播入队）耗时
        prof.emit("fault.ui_render_ms", prof.now_ms() - t0)
        # fault.pose_e2e_ms 口径：帧捕获(Frame.ts_ms，MonoClock 同钟)→骨架上屏端到端
        prof.emit("fault.pose_e2e_ms", self.clock.now_ms() - kp.ts_ms)
        # L2 本地关键点上行的「是否上行」策略在 router（_maybe_upload_local_kpts
        # 经 kpts_uplink 回调到达此处）；app 只保留传输。

    def _send_kpts_up(self, kp, tier: str, infer_ms: float) -> None:
        self.link.send(MsgType.POSE_KPTS_UP, ref=kp.frame_seq,
                       meta={"src": "local", "tier": tier,
                             "infer_ms": round(infer_ms, 3),
                             "det": True},
                       payload=pack_keypoints(kp.ts_ms, kp.frame_seq, kp.pts))

    def _on_action(self, code: str, text: str, ts_ms: float) -> None:
        self._bus.publish({"type": "action", "code": code, "text": text, "ts_ms": ts_ms})

    # ---- 出题条与面试官追问（UI 事件） ----

    def _publish_question(self) -> None:
        q = self.questions.current()
        self._bus.publish({"type": "question", "rubric_id": self.questions.rubric_id(),
                           "text": str(q.get("text", "")),
                           "index": self.questions.index, "total": self.questions.total})

    def _on_next_question(self, payload: dict) -> dict:
        """NEXT_QUESTION 落地：环形轮换到下一题，评分口径随 rubric_provider 自动跟随。"""
        q = self.questions.advance()
        self.turn.on_advance()
        self._publish_question()
        return {"rubric_id": self.questions.rubric_id(), "text": str(q.get("text", "")),
                "index": self.questions.index, "total": self.questions.total}

    def _auto_advance(self) -> None:
        """结束语命中/静音超时的自动切题：同一落点（advance + 广播新题）。"""
        q = self.questions.advance()
        self.turn.on_advance()
        self._publish_question()
        log.info("auto next question: rubric=%s text=%s",
                 self.questions.rubric_id(), str(q.get("text", "")))

    def _on_score(self, result: ScoreResult, ts_ms: float = 0.0) -> None:
        # 本地/远端评分统一出口（dispatcher.on_result 与 router.on_score 同一函数，
        # 远端成功路径只经 poll→router.on_score，本地/兜底路径经 dispatcher._emit）
        rubric = self.questions.entry_by_id(result.rubric_id)
        thr = float(rubric.get("off_topic_threshold", 0.5))
        wrong = bool(result.off_topic)
        wrong_p = float(result.wrong_prob)
        verdict_conf = max(wrong_p, 1.0 - wrong_p)  # 判定置信度 = 报告侧概率
        self._bus.publish({"type": "metric", "score": {
            "sentence_id": result.sentence_id, "choice": list(result.choice),
            "score": dict(result.score), "off_topic": wrong,
            "wrong_prob": round(wrong_p, 3), "ot_thr": thr,
            "confidence": float(result.confidence), "engine": result.engine}})
        fw = self.advisor.on_score(result, rubric)
        if fw is not None:
            self._bus.publish({"type": "follow_up", "tier": fw.tier, "text": fw.text})
        log.info("score sid=%s engine=%s choice=%s score=%s 判断错误=%s 置信度=%.2f fu=%s",
                 result.sentence_id, result.engine, result.choice, result.score,
                 wrong, verdict_conf, fw.tier if fw is not None else "-")
        # 绿色（答得好）→ 自动切下一题：评分须属于当前题（旧题迟到的回流不切，防跳题）
        if self.turn.on_score(result.rubric_id, self.questions.rubric_id(),
                              dict(result.score), wrong):
            self._auto_advance()

    def _on_link_status(self, state: str, detail: str) -> None:
        self._link_state = state
        self._publish_status()

    def _publish_status(self) -> None:
        self._bus.publish({"type": "status", "server": self._link_state, "link": "ok"})

    def _publish_placement(self) -> None:
        p = self.executor.placement if self.executor else None
        if p is None:
            return
        self._bus.publish({
            "type": "placement", "tier": p.tier, "epoch": p.epoch,
            "reason": getattr(p.reason, "value", p.reason),
            "branches": {b: {"backend": "local" if a.side == "client" else "remote",
                             "tier": a.tier}
                         for b, a in p.assignments.items()}})
