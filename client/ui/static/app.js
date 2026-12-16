"use strict";

/* 面试者 UI 前端：原生 JS，无框架。
 * 连 ws://<location.host>/ws；文本帧=JSON 事件（subtitle/placement/action/status/
 * metric/question/follow_up），二进制帧=1B kind + payload。断线 1s 自动重连。 */

// ===== 协议常量 =====

// MediaPipe Pose 33 点标准连接（mp.solutions.drawing_utils.POSE_CONNECTIONS，v0.10.21 导出），35 条边
const POSE_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10],
  [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [29, 31], [31, 27],
  [24, 26], [26, 28], [28, 30], [30, 32], [32, 28],
];

const KIND_SKELETON = 0x01;   // 1B kind + 33×4 float32 LE（x,y,z,visibility 归一化）
const KIND_THUMBNAIL = 0x02;  // 1B kind + JPEG bytes
const POINTS = 33;
const SKELETON_BYTES = 1 + POINTS * 4 * 4; // 529

const COLOR_LOCAL = "#00e5ff";   // 双端颜色约定：本地=青
const COLOR_REMOTE = "#ff9100";  // 远程=橙
const RECONNECT_MS = 1000;
const ACTION_COOLDOWN_MS = 0;       // 后端已边沿触发（改了才再报），前端不去重
const ACTION_HIDE_MS = 1000;        // 检查卡片显示 1s（用户要求：快）
const HIDE_VIS = 0.5;             // mean visibility 低于此值隐藏骨架

// ===== DOM 与状态 =====

const $ = (id) => document.getElementById(id);
const canvas = $("skeleton");
const ctx = canvas.getContext("2d");
const thumb = $("thumb");
const subText = $("sub-text");
const banner = $("banner");
const bannerText = $("banner-text");
const metricsEl = $("metrics");
const reasonEl = $("placement-reason");
const chips = { pose: $("chip-pose"), asr: $("chip-asr"), score: $("chip-score") };
const spHits = $("sp-hits"), spDims = $("sp-dims"), spFlag = $("sp-flag");

let ws = null;
let curSentenceId = null;
let lastPoseBackend = "local"; // 骨架颜色跟随最近 placement.pose.backend
let thumbUrl = null;
let bannerTimer = 0;
const actionCooldown = new Map(); // code -> performance.now()

// ===== WS 连接（断线 1s 自动重连）=====

function connect() {
  setServerDot("connecting");
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => setServerDot("up");
  ws.onmessage = (e) => {
    if (typeof e.data === "string") {
      try {
        handleEvent(JSON.parse(e.data));
      } catch { /* 坏帧忽略，不致命 */ }
    } else {
      handleBinary(e.data);
    }
  };
  ws.onclose = () => {
    setServerDot("down");
    setTimeout(connect, RECONNECT_MS);
  };
  ws.onerror = () => ws.close();
}

// ===== JSON 事件处理 =====

function handleEvent(evt) {
  switch (evt.type) {
    case "subtitle": return onSubtitle(evt);
    case "placement": return onPlacement(evt);
    case "action": return onAction(evt);
    case "status": return onStatus(evt);
    case "metric": return onMetric(evt);
    case "question": return onQuestion(evt);
    case "follow_up": return onFollowUp(evt);
  }
}

// 字幕条：同 sentence_id 覆盖更新；句切换淡入；final 白字
function onSubtitle(evt) {
  if (evt.sentence_id !== curSentenceId) {
    curSentenceId = evt.sentence_id;
    subText.classList.remove("fade", "final");
    void subText.offsetWidth; // 重置动画
    subText.classList.add("fade");
  }
  subText.textContent = evt.text ?? "";
  subText.classList.toggle("final", !!evt.final);
}

// 档位徽章：L 档大 chip + 三支路小 chip
function onPlacement(evt) {
  const tierChip = $("badge-tier");
  const t = String(evt.tier ?? "—");
  tierChip.textContent = t.startsWith("L") || t === "—" ? t : `L${t}`;
  const br = evt.branches || {};
  for (const name of ["pose", "asr", "score"]) {
    const b = br[name];
    const el = chips[name];
    el.textContent = branchLabel(name, b);
    el.classList.toggle("local", !!b && b.backend !== "remote");
    el.classList.toggle("remote", !!b && b.backend === "remote");
  }
  reasonEl.textContent = evt.reason ? `· ${evt.reason}` : "";
  if (br.pose && br.pose.backend) lastPoseBackend = String(br.pose.backend);
}

// 分支 chip 文案：pose:c1 本地 / asr:remote paraformer / score:local laya（档位随 placement 实时变化）
function branchLabel(name, b) {
  if (!b) return `${name}: —`;
  const tier = String(b.tier ?? "—");
  const short = tier.split("-")[0];
  if (b.backend === "remote") return `${name}:remote ${short}`;
  if (name === "pose") return `${name}:${tier} 本地`;
  return `${name}:local ${tier}`;
}

// 提示卡片：后端边沿触发 + 持续违规 2s 重报，前端不去重；显示 1s 自动消隐
function onAction(evt) {
  const now = performance.now();
  const last = actionCooldown.get(evt.code) ?? -Infinity;
  if (now - last < ACTION_COOLDOWN_MS) return;
  actionCooldown.set(evt.code, now);
  bannerText.textContent = evt.text || evt.code;
  banner.classList.add("show");
  clearTimeout(bannerTimer);
  bannerTimer = setTimeout(() => banner.classList.remove("show"), ACTION_HIDE_MS);
}

// 顶部状态点：server: up/connecting/down、link: ok/limited
function onStatus(evt) {
  if (evt.server) setServerDot(String(evt.server));
  if (evt.link) setLinkDot(String(evt.link));
}

const SERVER_LABEL = { up: "server: up", connecting: "server: connecting", down: "server: down" };
const LINK_LABEL = { ok: "link: ok", limited: "link: limited" };

function setServerDot(state) {
  const dot = $("dot-server");
  dot.className = `dot ${state}`;
  $("lbl-server").textContent = SERVER_LABEL[state] || state;
}

function setLinkDot(state) {
  const dot = $("dot-link");
  dot.className = `dot ${state}`;
  $("lbl-link").textContent = LINK_LABEL[state] || state;
}

// 迷你仪表文本（字段缺省跳过）
function onMetric(m) {
  const parts = [];
  if (isFinite(m.pose_fps)) {
    parts.push(`pose ${m.pose_fps.toFixed(1)}fps` + (isFinite(m.pose_infer_ms) ? `/${m.pose_infer_ms.toFixed(1)}ms` : ""));
  }
  if (isFinite(m.asr_rtf)) parts.push(`asr rtf ${m.asr_rtf.toFixed(2)}`);
  if (isFinite(m.score_infer_ms)) parts.push(`score ${m.score_infer_ms.toFixed(1)}ms`);
  if (isFinite(m.e2e_pose_ms)) parts.push(`e2e ${m.e2e_pose_ms.toFixed(1)}ms`);
  metricsEl.textContent = parts.join(" · ") || "—";
  if (m.score) renderScore(m.score);
}
// ===== 出题条与面试官追问（题库轮换 + 评分驱动三档话术） =====

const QUESTION_POPUP_MS = 6000;  // 切题弹窗自动消隐（与追问气泡同节奏）
let questionPopupTimer = 0;
let lastQuestionText = null;

function onQuestion(evt) {
  // 切题判定用原文文本比较：同题重发（重连回放等）不弹，仅真正换题时重放一次
  if (evt.text && evt.text !== lastQuestionText) {
    lastQuestionText = evt.text;
    showQuestionPopup(evt.text, evt.total ? `第 ${evt.index}/${evt.total} 题` : "");
  }
  $("q-text").textContent = evt.text || "—";
  $("q-num").textContent = evt.total ? `第 ${evt.index}/${evt.total} 题` : "";
}

// 切题弹窗：居中整题原文重放（textContent 直出，不做任何加工），数秒后自动消隐
function showQuestionPopup(text, num) {
  $("qp-num").textContent = num;
  $("qp-text").textContent = text;
  const el = $("question-popup");
  el.classList.add("show");
  clearTimeout(questionPopupTimer);
  questionPopupTimer = setTimeout(() => el.classList.remove("show"), QUESTION_POPUP_MS);
}

const FOLLOWUP_HIDE_MS = 6000;   // 追问气泡自动消隐
let followupTimer = 0;

function onFollowUp(evt) {
  const el = $("followup");
  // 追问里点名的采分点用它的专属颜色（与评分面板命中标签同色，视觉关联）
  el.innerHTML = (evt.text || "").replace(/「(.+?)」/g,
    (_m, label) => `「<span style="color:${colorFor(label)}">${label}</span>」`);
  el.className = "show " + (evt.tier || "mid");
  clearTimeout(followupTimer);
  followupTimer = setTimeout(() => el.classList.remove("show"), FOLLOWUP_HIDE_MS);
}

// ===== 评分反馈渲染（laya/rule 统一出口 type:"metric" score 字段，app.py _on_score 发布）=====

// 采分点预选颜色：按首次出现顺序分配（同题内各采分点必不同色，同一采分点恒同色）
const HIT_COLORS = ["#4fc3f7", "#ffb74d", "#81c784", "#ba68c8", "#f06292", "#4db6ac", "#ffd54f", "#ef9a9a"];
const labelColors = new Map();

function colorFor(label) {
  if (!labelColors.has(label)) labelColors.set(label, HIT_COLORS[labelColors.size % HIT_COLORS.length]);
  return labelColors.get(label);
}

function renderScore(s) {
  if (!s) return;
  const hits = Array.isArray(s.choice) ? s.choice : [];
  const hitConf = isFinite(s.confidence) ? `<span class="paren">（置信 ${(s.confidence * 100).toFixed(0)}%）</span>` : "";
  spHits.className = hits.length ? "" : "none";
  spHits.innerHTML = hits.length
    ? '采分点: ' + hits.map((k) =>
        `<span class="hit-chip" style="color:${colorFor(k)};border-color:${colorFor(k)}">${k}</span>`).join("") + hitConf
    : "采分点: 暂未命中";
  const dims = Object.entries(s.score || {});
  const vals = dims.map(([, v]) => Number(v)).filter(isFinite);
  const avg = vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0;
  // 维度分着色：与追问三档阈值一致（≥3.5 绿 / 2.5~3.5 蓝 / <2.5 红）
  spDims.style.color = !vals.length ? "var(--dim)"
    : avg >= 3.5 ? "var(--green)"
    : avg >= 2.5 ? "var(--cyan)"
    : "var(--red)";
  const confPct = isFinite(s.confidence) ? `<span class="paren">（置信 ${(s.confidence * 100).toFixed(0)}%）</span>` : "";
  spDims.innerHTML = (dims.length
    ? "维度: " + dims.map(([k, v]) => `${k} ${Number(v).toFixed(1)}`).join(" / ")
    : "维度: —") + confPct;
  const wrongProb = Number(s.wrong_prob);
  // 偏题行恒显模型给出的真实错误概率；判错时红色警示，否则浅灰
  const otPct = isFinite(wrongProb) ? `${(wrongProb * 100).toFixed(0)}%` : "—";
  spFlag.textContent = s.off_topic ? `⚠ 偏题 ${otPct}` : `偏题 ${otPct}`;
  spFlag.className = s.off_topic ? "warn" : "paren";
}

// ===== 二进制帧处理 =====

function handleBinary(buffer) {
  const view = new DataView(buffer);
  if (view.byteLength < 1) return;
  const kind = view.getUint8(0);
  if (kind === KIND_SKELETON) {
    if (view.byteLength >= SKELETON_BYTES) drawSkeleton(view);
  } else if (kind === KIND_THUMBNAIL) {
    if (view.byteLength > 1) showThumb(new Uint8Array(buffer, 1));
  }
}

// 骨架 canvas：33×4 float32 LE → 折线绘制；颜色由最近 placement.pose.backend 决定
function drawSkeleton(view) {
  const pts = new Float32Array(POINTS * 4);
  for (let i = 0; i < pts.length; i++) pts[i] = view.getFloat32(1 + i * 4, true); // LE
  let visSum = 0;
  for (let i = 0; i < POINTS; i++) visSum += pts[i * 4 + 3];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (visSum / POINTS < HIDE_VIS) return; // mean visibility<0.5 隐藏
  const color = lastPoseBackend === "remote" ? COLOR_REMOTE : COLOR_LOCAL;
  const w = canvas.width, h = canvas.height;
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.lineCap = "round";
  ctx.beginPath();
  for (const [a, b] of POSE_CONNECTIONS) {
    ctx.moveTo(pts[a * 4] * w, pts[a * 4 + 1] * h);
    ctx.lineTo(pts[b * 4] * w, pts[b * 4 + 1] * h);
  }
  ctx.stroke();
  ctx.fillStyle = color;
  for (let i = 0; i < POINTS; i++) {
    ctx.beginPath();
    ctx.arc(pts[i * 4] * w, pts[i * 4 + 1] * h, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

// 缩略图：剩余字节 → blob → img.src（旧 URL 及时回收）
function showThumb(bytes) {
  const blob = new Blob([bytes], { type: "image/jpeg" });
  if (thumbUrl) URL.revokeObjectURL(thumbUrl);
  thumbUrl = URL.createObjectURL(blob);
  thumb.src = thumbUrl;
}

// ===== 影像舞台自适应：按 main 可用面积 4:3 等比铺满（窗口缩放实时跟随） =====
// 4:3 不变是硬约束：骨架归一化坐标与缩略图对齐依赖舞台不变形
const stageEl = $("stage");
const mainEl = document.querySelector("main");

function fitStage() {
  const scale = Math.min(mainEl.clientWidth / 4, mainEl.clientHeight / 3);
  stageEl.style.width = `${Math.floor(scale * 4)}px`;
  stageEl.style.height = `${Math.floor(scale * 3)}px`;
}

window.addEventListener("resize", fitStage);
fitStage();

connect();
