/* components.js — 泳道图（SVG）、网速曲线（uPlot）、六信号数字瓦片、日志流、命令面板 */
const SWIM = { W: 520, top: 34, colFixC: 52, colMovC: 174, colMovS: 300, colFixS: 414, shadeX: 289 };

export function renderSwimlane(el) {
  const lanes = [["pose", ["cap", "enc", "infer", "pack", "render"]],
                 ["asr", ["mic", "opus", "dec", "partial", "caption"]],
                 ["score", ["sbuf", "scorer", "result", "panel"]]];
  // viewBox 宽固定、高按容器实际比例展开 → meet 恰好撑满面板，不留 letterbox
  const cw = Math.max(el.clientWidth, 260), ch = Math.max(el.clientHeight, 220);
  const H = Math.round(Math.min(1500, Math.max(420, SWIM.W * ch / cw)));
  el.innerHTML = `<svg id="swim" width="100%" height="100%" viewBox="0 0 ${SWIM.W} ${H}">
    <rect id="srv-shade" x="${SWIM.shadeX}" y="0" width="${SWIM.W - 4 - SWIM.shadeX}" height="${H}" fill="#8b95a1" opacity="0"/>
    <text x="52" y="20" class="lbl">客户端</text>
    <text x="414" y="20" class="lbl">服务器</text></svg>`;
  const svg = el.querySelector("svg");
  const NS = "http://www.w3.org/2000/svg";
  const nodes = {};
  const FIXED_TOP = new Set(["cap", "mic"]);     // 客户端侧固定对·堆叠上位
  const FIXED_LOW = new Set(["enc", "opus"]);    // 堆叠下位
  const band = (H - SWIM.top) / 3;
  lanes.forEach(([branch, ids], li) => {
    const cy = SWIM.top + band * (li + 0.5);
    svg.insertAdjacentHTML("beforeend",
      `<text x="6" y="${cy + 4}" class="lane">${branch}</text>
       <line x1="44" y1="${cy}" x2="514" y2="${cy}" class="lane-line"/>`);
    ids.forEach((id) => {
      const movable = !["cap", "enc", "render", "mic", "opus", "caption", "sbuf", "panel"].includes(id);
      let x, y;
      if (movable) { x = SWIM.colMovC; y = cy - 46; }              // 可迁移对·堆叠上位
      else if (FIXED_TOP.has(id)) { x = SWIM.colFixC; y = cy - 46; }
      else if (FIXED_LOW.has(id)) { x = SWIM.colFixC; y = cy + 2; }
      else if (id === "sbuf") { x = SWIM.colFixC; y = cy - 20; }
      else { x = SWIM.colFixS; y = cy - 20; }                      // 服务器侧固定单节点
      const g = document.createElementNS(NS, "g");
      g.setAttribute("transform", `translate(${x},${y})`);
      g.setAttribute("data-node", id);
      g.dataset.y = y;
      g.innerHTML = `<rect width="104" height="40" rx="6" class="node ${movable ? "mov" : "fix"}"/>` +
        (movable
          ? `<text x="52" y="16" text-anchor="middle" class="ntext">${id}</text>
             <text x="52" y="33" text-anchor="middle" class="ntext ntier"></text>`
          : `<text x="52" y="25" text-anchor="middle" class="ntext">${id}</text>`);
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
  const fp = pose.params && pose.params.fps;
  const poseTier = (pose.tier || "") + (fp ? ` @${fp}fps` : "");
  const put = (id, side, tier) => {
    const g = nodes[id];
    if (!g) return;
    g.setAttribute("transform",
      `translate(${side === "client" ? SWIM.colMovC : SWIM.colMovS},${g.dataset.y})`);
    const t = g.querySelector(".ntier");
    if (t) {
      t.textContent = tier || "";
      // 超长档位名压缩到节点框内（短文本不拉伸，保持自然字距）
      if ((tier || "").length > 16) t.setAttribute("textLength", 96);
      else t.removeAttribute("textLength");
    }
  };
  put("infer", pose.side, poseTier); put("pack", pose.side, poseTier);
  put("dec", asr.side, asr.tier || ""); put("partial", asr.side, asr.tier || "");
  put("scorer", score.side, score.tier || ""); put("result", score.side, score.tier || "");
}

export function updateSrvShade(svgEl, tier) {
  const shade = svgEl.querySelector("#srv-shade");
  if (shade) shade.setAttribute("opacity", tier === "L3" ? 0.25 : 0);
}

export function createSpeedPlot(el) {
  const data = [[], [], []]; // t, burst, passive（ewma 是决策内部量：只上 BW 瓦片数字，不上主线图）
  const opts = {
    width: el.clientWidth || 420, height: 200, title: "网速 Mbps",
    legend: { show: false },   // 内置图例是 table 结构且官方 css 缺失
    scales: { x: { time: false },
              // 基线 25 Mbps（弱网演示刻度）；健康局域网实测更高，轴顶自动上探避免线画出框外
              y: { range: (u, dmin, dmax) => [0, Math.max(25, Math.ceil((dmax * 1.15) / 5) * 5)] } },
    axes: [{}, {}],
    series: [{}, { label: "burst", stroke: "#e0912f", width: 1,
                   // 圆点只标孤立样本（距前点 ≥2s）：uPlot 默认按点密度自动开关，才会忽有忽无
                   points: { show: (u, si, di) => di === 0 || u.data[0][di] - u.data[0][di - 1] >= 2 } },
             { label: "passive", stroke: "#3e8e5a", width: 1,
               points: { show: (u, si, di) => di === 0 || u.data[0][di] - u.data[0][di - 1] >= 2 } }],
  };
  const plot = new uPlot(opts, data, el);
  el.insertAdjacentHTML("beforeend",
    '<div class="plot-legend">' +
    // 图例列上图的两条探测线；ewma 是决策内部量，只走 BW 瓦片数字
    opts.series.slice(1).map((s) => `<span><i style="background:${s.stroke}"></i>${s.label}</span>`).join("") +
    '</div>');
  return {
    push(t, burst, passive) {
      data[0].push(t); data[1].push(burst ?? null); data[2].push(passive ?? null);
      if (data[0].length > 7200) {
        for (const d of data) d.shift();
      }
      plot.setData(data);
    },
  };
}

export function renderSignals(el, thresholds) {
  // 六信号纯数字瓦片：[标签, 单位, 取值, 阈值, 方向(1=越高越差, 0=越低越差)]
  // 颜色分界 = 展示口径，与决策阈值（rtf_max=0.9 / laya_max_ms=500）解耦：
  // 日常值 RTF≈0.5-0.7、laya≈400-500ms（发生在句间不碰实时预算）应显绿，别让面板天天像报警
  const defs = [["RTT", "ms", (v) => v.rtt, thresholds.rtt_up_ms || 500, 1],
                ["BW", "Mbps", (v) => v.bw, thresholds.bw_l0_down || 6.5, 0],
                ["积压", "KB", (v) => v.backlog_kb, 256, 1],
                ["fps", "", (v) => v.fps, thresholds.fps_min || 18, 0],
                ["RTF", "", (v) => v.rtf, 1.2, 1],
                ["laya", "ms", (v) => v.laya, 1500, 1]];
  el.innerHTML = defs.map(([n, u], i) =>
    `<div class="tile" id="g${i}"><span class="tile-label">${n}</span>` +
    `<span class="tile-main"><span class="tile-value">—</span><span class="tile-unit">${u}</span></span></div>`).join("");
  const tiles = defs.map((_, i) => document.getElementById("g" + i));
  const fmt = (x) => Number.isInteger(x) ? String(x) : x.toFixed(2).replace(/\.?0+$/, "");
  return {
    update(v) {
      defs.forEach(([, , get, limit, dir], i) => {
        const t = tiles[i];
        if (!t) return;
        const val = get(v);
        if (val == null) return;  // 部分更新：只刷本次携带的信号，其余瓦片保留上次值（不出横杠）
        t.querySelector(".tile-value").textContent = fmt(val);

        const r = val / limit;
        t.className = "tile " + (dir ? (r < 0.6 ? "ok" : r < 0.85 ? "warn" : "bad")
                                     : (r >= 1 ? "ok" : r >= 0.5 ? "warn" : "bad"));
      });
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
