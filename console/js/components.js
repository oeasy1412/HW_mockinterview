/* components.js — 泳道图（SVG）、网速曲线（uPlot）、六信号仪表（echarts）、日志流、命令面板 */
export function renderSwimlane(el) {
  const lanes = [["pose", ["cap", "enc", "infer", "pack", "render"]],
                 ["asr", ["mic", "opus", "dec", "partial", "caption"]],
                 ["score", ["sbuf", "scorer", "result", "panel"]]];
  el.innerHTML = `<svg id="swim" width="100%" height="100%" viewBox="0 0 660 430">
    <rect id="srv-shade" x="340" y="0" width="280" height="430" fill="#888" opacity="0"/>
    <text x="60" y="16" class="lbl">客户端</text><text x="400" y="16" class="lbl">服务器</text></svg>`;
  const svg = el.querySelector("svg");
  const NS = "http://www.w3.org/2000/svg";
  const nodes = {};
  lanes.forEach(([branch, ids], li) => {
    const y0 = 30 + li * 130;
    svg.insertAdjacentHTML("beforeend",
      `<text x="6" y="${y0 + 65}" class="lane">${branch}</text>
       <line x1="30" y1="${y0 + 80}" x2="640" y2="${y0 + 80}" class="lane-line"/>`);
    ids.forEach((id, i) => {
      const movable = !["cap", "enc", "render", "mic", "opus", "caption", "sbuf", "panel"].includes(id);
      const x = movable ? 200 : (i <= 1 ? 50 : 400);
      const g = document.createElementNS(NS, "g");
      g.setAttribute("transform", `translate(${x},${y0 + 22})`);
      g.setAttribute("data-node", id);
      g.innerHTML = `<rect width="120" height="36" rx="6" class="node ${movable ? "mov" : "fix"}"/>
        <text x="60" y="23" text-anchor="middle" class="ntext">${id}</text>`;
      svg.appendChild(g);
      nodes[id] = g;
    });
  });
  return nodes;
}

export function updateSwimlane(nodes, assignments, tiers) {
  const pose = assignments.pose || {};
  const asr = assignments.asr || {};
  const score = assignments.score || {};
  const poseX = pose.side === "client" ? 200 : 400;
  const asrX = asr.side === "client" ? 200 : 400;
  const scX = score.side === "client" ? 200 : 400;
  if (nodes.infer) nodes.infer.setAttribute("transform", `translate(${poseX},52)`);
  if (nodes.pack) nodes.pack.setAttribute("transform", `translate(${poseX},52)`);
  if (nodes.infer) nodes.infer.querySelector("text").textContent =
    `infer ${pose.tier || ""} @${(pose.params && pose.params.fps) || ""}fps`;
  if (nodes.dec) nodes.dec.setAttribute("transform", `translate(${asrX},182)`);
  if (nodes.partial) nodes.partial.setAttribute("transform", `translate(${asrX},182)`);
  if (nodes.dec) nodes.dec.querySelector("text").textContent = `dec ${asr.tier || ""}`;
  if (nodes.scorer) nodes.scorer.setAttribute("transform", `translate(${scX},312)`);
  if (nodes.result) nodes.result.setAttribute("transform", `translate(${scX},312)`);
  if (nodes.scorer) nodes.scorer.querySelector("text").textContent = `scorer ${score.tier || ""}`;
}

export function updateSrvShade(svgEl, tier) {
  const shade = svgEl.querySelector("#srv-shade");
  if (shade) shade.setAttribute("opacity", tier === "L3" ? 0.25 : 0);
}

export function createSpeedPlot(el, thresholds) {
  const data = [[], [], [], []]; // t, ewma, burst, passive
  const opts = {
    width: el.clientWidth || 420, height: 220, title: "网速 Mbps",
    scales: { x: { time: false }, y: { range: [0, 25] } },
    axes: [{}, { splits: [0, 5, 10, 15, 20, 25] }],
    series: [{}, { label: "ewma", stroke: "#4fc3f7", width: 2 },
             { label: "burst", stroke: "#ffd54f", width: 1 },
             { label: "passive", stroke: "#81c784", width: 1 }],
    hooks: { draw: [(u) => {
      const ctx = u.ctx;
      const refs = [thresholds.bw_l2_up, thresholds.bw_l1_down, thresholds.bw_l1_up,
                    thresholds.bw_l0_down, thresholds.bw_l0_up || 8];
      ctx.save();
      ctx.strokeStyle = "#e57373"; ctx.setLineDash([4, 4]); ctx.lineWidth = 1;
      [...new Set(refs)].forEach((v) => {
        if (v > 0 && v < 25) { const y = u.valToPos(v, "y");
          ctx.beginPath(); ctx.moveTo(u.bbox.left, y); ctx.lineTo(u.bbox.left + u.bbox.width, y); ctx.stroke(); }
      });
      ctx.restore();
    }] },
  };
  const plot = new uPlot(opts, data, el);
  return {
    push(t, ewma, burst, passive) {
      data[0].push(t); data[1].push(ewma); data[2].push(burst); data[3].push(passive);
      if (data[0].length > 7200) { data[0].shift(); data[1].shift(); data[2].shift(); data[3].shift(); }
      plot.setData(data);
    },
  };
}

export function renderSignals(el, thresholds) {
  const defs = [["RTT ms", 500, thresholds.rtt_up_ms], ["BW Mbps", 25, thresholds.bw_l0_down || 6.5],
                ["积压 KB", 1024, 256], ["fps", 60, thresholds.fps_min || 18],
                ["RTF", 2, thresholds.rtf_max || 0.9], ["laya ms", 1000, thresholds.laya_max_ms || 500]];
  el.innerHTML = defs.map(([n], i) => `<div class="gauge" id="g${i}"></div>`).join("");
  const charts = defs.map(([name, max, warn], i) => echarts.init(document.getElementById("g" + i), null, { renderer: "canvas" })
    .setOption({
      series: [{ type: "gauge", min: 0, max, startAngle: 210, endAngle: -30,
        progress: { show: true }, detail: { fontSize: 12, offsetCenter: [0, "60%"], formatter: "{value}" },
        title: { fontSize: 11 },
        axisLine: { lineStyle: { width: 8, color: [[0.6, "#66bb6a"], [0.85, "#ffd54f"], [1, "#ef5350"]] } },
        data: [{ value: 0, name }] }],
    }));
  return {
    update(v) {
      const vals = [v.rtt, v.bw, v.backlog_kb, v.fps, v.rtf, v.laya];
      charts.forEach((c, i) => c.setOption({ series: [{ data: [{ value: vals[i] ?? 0, name: defs[i][0] }] }] }));
    },
  };
}

export function appendLog(el, { ts, level, kind, text }) {
  const div = document.createElement("div");
  div.className = "logline " + (level || "info");
  div.textContent = `${ts} ${kind.padEnd(22)} ${text}`;
  el.appendChild(div);
  while (el.childElementCount > 2000) el.removeChild(el.firstChild);
  if (!el.dataset.paused) el.scrollTop = el.scrollHeight;
}

export function setPaused(el, paused) { el.dataset.paused = paused ? "1" : ""; }

export function toast(msg, level = "info") {
  const t = document.createElement("div");
  t.className = "toast " + level;
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3500);
}
