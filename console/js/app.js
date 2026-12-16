/* app.js — boot：/api/snapshot bootstrap → WS 接管；事件路由；热键面板 */
import { connectTelemetry, connectControl } from "./ws.js";
import { createStore } from "./state.js";
import { renderSwimlane, updateSwimlane, updateSrvShade, createSpeedPlot,
         renderSignals, appendLog, setPaused, toast } from "./components.js";

const store = createStore();
const $ = (id) => document.getElementById(id);
let thresholds = {};
let plot = null, tiles = null, swimNodes = null;
let ctrl = null;
let injectRate = 0;  // 注入生效期间 BW 瓦片钉在注入值上（测量被钳住，注入值即网络事实）

function fmtTs(ev) {
  const d = new Date(ev.wall_ts_ms || Date.now());
  return d.toTimeString().slice(0, 8) + "." + String(d.getMilliseconds()).padStart(3, "0");
}

function logLine(level, kind, text) {
  appendLog($("log"), { ts: fmtTs({ wall_ts_ms: Date.now() }), level, kind, text });
}

// 全局错误捕获：任何 JS 运行时错误直接显示在日志面板（自诊断，不用开 F12）
window.addEventListener("error", (e) =>
  logLine("fault", "js", `${e.message} @${(e.filename || "").split("/").pop()}:${e.lineno}`));
window.addEventListener("unhandledrejection", (e) =>
  logLine("fault", "js", String(e.reason)));

function onSnapshot(s) {
  thresholds = s.thresholds || {};
  $("tier").textContent = "tier=" + (s.tier ?? "?");
  $("tier").className = "badge tier-" + (s.tier ?? "NA");
  $("epoch").textContent = "epoch=" + s.epoch;
  $("state").textContent = "state=" + s.state;
  $("state").className = "badge st-" + s.state;
  // R5：FORCE 钉住态徽章（ttl 倒计时 / 保持到下一条命令）
  const f = s.force || {};
  const fEl = $("force");
  if (f.active) {
    fEl.className = "badge f-on";
    fEl.textContent = (f.until_ms != null)
      ? "FORCE 剩余 " + Math.max(0, Math.round((f.until_ms - s.ts_ms) / 1000)) + "s"
      : "FORCE 保持中（0 解除）";
  } else {
    fEl.className = "badge f-off";
    fEl.textContent = "";
  }
  $("conn").textContent = (s.client_connected ? "◉9300 " : "○9300 ") +
    (telUp ? "◉9301 " : "○9301 ") + (httpUp ? "◉10300" : "○10300");
  updateSwimlane(swimNodes, s.assignments || {}, thresholds);
  updateSrvShade(document.querySelector("#swim"), s.tier);
}

let telUp = false, httpUp = false;

function routeEvent(ev) {
  const v = ev.value || {};
  const nowS = (ev.ts_ms || Date.now()) / 1000;
  switch (ev.kind) {
    case "net.bw_probe":
      // 未测得（注入/断网 fresh=false）时本秒不更新：瓦片保留最后读数、曲线停走，不出横杠
      if (!v.fresh || v.ewma_mbps == null) break;
      store.ring("bw", nowS, v);
      plot && plot.push(nowS, v.burst_mbps, v.passive_mbps);  // 上图 = burst/passive；ewma 只进 BW 瓦片
      if (!injectRate) tiles && tiles.update({ bw: v.ewma_mbps });
      break;
    case "fault.inject": {
      // 注入设置/解除/到期统一从这条事件上墙：徽章 + BW 瓦片钉值 + toast
      const el = $("inject");
      injectRate = v.rate_mbps > 0 ? v.rate_mbps : 0;
      if (injectRate > 0) {
        el.className = "badge i-on";
        el.textContent = `弱网注入 ${injectRate}Mbps` + (v.ttl_s > 0 ? ` · ${v.ttl_s}s` : "");
        tiles && tiles.update({ bw: injectRate });
        logLine("fault", "inject", `媒体面限速 ${injectRate}Mbps 生效，带宽以注入值为准`);
        toast(`弱网注入 ${injectRate}Mbps 生效`, "err");
      } else {
        el.className = "badge i-off";
        el.textContent = "";
        logLine("ack", "inject", "限速已解除，带宽恢复实时测量");
        toast("弱网注入已解除", "ok");
      }
      break;
    }

    case "net.rtt_ms":
      // 瓦片只认 hub 聚合事件（有 ewma_ms 键）：决策器同源，秒级一条稳定不跳；
      // 探测原始事件（无 ewma_ms 键）只进平滑器，不上墙
      if ("ewma_ms" in v) tiles && tiles.update({ rtt: v.ewma_ms ?? v.rtt_ctrl_ms ?? v.rtt_data_ms });
      break;
    case "ws.backlog_bytes":
      tiles && tiles.update({ backlog_kb: Math.round((v.bytes_max || 0) / 1024) });
      break;
    case "pose.fps":
      tiles && tiles.update({ fps: v.fps });
      break;
    case "asr.rtf":
      // server 中转块只带 rtf_last（rtf_ewma 仅本地引擎有），回退取值否则 server-asr 档瓦片恒空白
      tiles && tiles.update({ rtf: v.rtf_ewma ?? v.rtf_last });

      break;
    case "score.infer_ms":
      tiles && tiles.update({ laya: v.infer_ms });
      break;
    case "fault.decider_event":
      logLine("ev", ev.kind, JSON.stringify(v));
      break;
    case "fault.decider_state":
      logLine("fsm", "FSM", `${v.from} → ${v.to} (${v.reason ?? ""})`);
      break;
    case "fault.decision_snapshot": {  // 决策快照（5s 一条）：档位+原因+输入信号
      const f = (x, sfx = "") => (x == null ? "—" : (typeof x === "number" ? x.toFixed(1) : x) + sfx);
      const bw = v.bw_mbps == null ? "—" : v.bw_mbps.toFixed(2) + "Mbps";
      const bl = v.backlog_bytes == null ? "—" : Math.round(v.backlog_bytes / 1024) + "KB";
      logLine("fsm", "决策快照",
        `fps=${f(v.fps)} bw=${bw} rtt=${f(v.rtt_ms, "ms")} 积压=${bl} → ${v.tier ?? "?"} (${v.reason ?? "—"})`);
      break;
    }
    case "placement.changed":
      logLine(v.ok ? "ack" : "nack", "PATCH/ACK", `epoch=${v.epoch} applied_ms=${v.applied_ms ?? "?"} ${v.reason ?? ""}`);
      break;
    case "fault.exec_ack":
      logLine("ack", "exec.ack", JSON.stringify(v));
      break;
    case "fault.exec_fail":
      logLine("nack", "exec.fail", JSON.stringify(v));
      break;
    case "fault.cmd_received":
      logLine("info", "cmd", JSON.stringify(v));
      break;
    default:
      if (ev.kind.startsWith("fault.")) logLine("fault", ev.kind, JSON.stringify(v));
  }
}

async function boot() {
  swimNodes = renderSwimlane($("swimlane"));
  plot = createSpeedPlot($("speed"));
  tiles = renderSignals($("signals"), thresholds);
  logLine("info", "boot", "console starting…");

  try {
    const r = await fetch("/api/snapshot");
    if (r.ok) onSnapshot(await r.json());
    httpUp = true;
  } catch (e) { logLine("fault", "http", "/api/snapshot 不可用（503/降级）"); }

  connectTelemetry("ws://" + location.hostname + ":9301", routeEvent, (up) => {
    telUp = up; logLine("info", "ws", "9301 " + (up ? "connected" : "lost"));
  });
  ctrl = connectControl("ws://" + location.hostname + ":9300", (msg) => {
    if (msg.push === "snapshot") onSnapshot(msg.payload);
    else if (msg.resp) {
      logLine(msg.resp === "ok" ? "ack" : "nack", "resp",
        `${msg.req_id ?? ""} ${JSON.stringify(msg.payload ?? {})}`);
      if (msg.resp === "ok" && msg.payload && msg.payload.applied_ms)
        toast(`epoch ${msg.epoch ?? ""} applied_ms=${msg.payload.applied_ms}`, "ok");
      if (msg.resp === "nack") toast("nack: " + (msg.payload && msg.payload.err), "err");
    }
  }, (up) => logLine("info", "ws", "9300 " + (up ? "connected" : "lost")));

  // 命令面板热键（避开 F1-F12）
  const force = (tier) => ctrl.request("FORCE_TIER", { tier, ttl_s: 0 });
  const releaseForce = () => ctrl.request("FORCE_TIER", { tier: "L3", ttl_s: 0, release: true });
  const inject = (rate, ttl) => ctrl.request("INJECT_WEAK_NET",
    { rate_mbps: rate, latency_ms: 0, loss_pct: 0, jitter_ms: 0, target: "media", ttl_s: ttl });
  const keymap = {
    "1": () => force("L0"), "2": () => force("L1"), "3": () => force("L2"), "4": () => force("L3"),
    "w": () => inject(2.1, 30), "W": () => inject(0.05, 30), "x": () => inject(0, 0), "X": () => inject(0, 0),
    "q": () => ctrl.request("NEXT_QUESTION", {}),  // 题库轮换：与 [Q] 按钮同路
    "0": () => releaseForce(),  // R5：解除 FORCE，回到自动决策
  };
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space") { e.preventDefault();
      const el = $("log"); setPaused(el, el.dataset.paused ? false : true);
      toast(el.dataset.paused ? "日志已暂停" : "日志已恢复"); return; }
    const fn = keymap[e.key];
    if (fn) { e.preventDefault(); fn().then((r) => {
      if (r.resp === "nack") toast("nack: " + (r.payload && r.payload.err), "err");
    }); }
  });
  document.querySelectorAll("[data-cmd]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const [cmd, ...args] = btn.dataset.cmd.split(":");
      if (cmd === "FORCE_TIER") force(args[0]).then((r) => r.resp === "nack" && toast("nack: " + r.payload.err, "err"));
      if (cmd === "FORCE_RELEASE") releaseForce().then(() => toast("FORCE 已解除，回到自动决策", "ok"));
      if (cmd === "INJECT") inject(parseFloat(args[0]), parseFloat(args[1] || 0))
        .then((r) => r.resp === "nack" && toast("nack: " + r.payload.err, "err"));
      if (cmd === "NEXT_QUESTION") ctrl.request("NEXT_QUESTION", {})
        .then((r) => r.resp === "nack" && toast("nack: " + (r.payload && r.payload.err), "err"));
    });
  });
  setInterval(async () => {  // 5s healthz 轮询
    try { const r = await fetch("/healthz"); httpUp = r.ok; } catch (e) { httpUp = false; }
  }, 5000);
}

boot();
