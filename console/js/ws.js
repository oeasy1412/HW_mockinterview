/* ws.js — :9300/:9301 连接（指数退避 1..30s；控制台 request Promise） */
export function connectTelemetry(url, onEvent, onState) {
  let ws = null, backoff = 1000, closed = false;
  function open() {
    ws = new WebSocket(url);
    ws.onopen = () => { backoff = 1000; onState && onState(true); };
    ws.onmessage = (m) => { for (const line of m.data.split("\n")) {
      if (line.trim()) { try { onEvent(JSON.parse(line)); } catch (e) {} } } };
    ws.onclose = () => { onState && onState(false);
      if (!closed) { setTimeout(open, backoff); backoff = Math.min(backoff * 2, 30000); } };
    ws.onerror = () => ws.close();
  }
  open();
  return { close() { closed = true; ws && ws.close(); } };
}

export function connectControl(url, onMsg, onState) {
  let ws = null, backoff = 1000, closed = false;
  const pending = new Map(); // req_id → {resolve, timer}
  let seq = 0;
  function open() {
    ws = new WebSocket(url);
    ws.onopen = () => { backoff = 1000; onState && onState(true);
      send({ t: "role", role: "console", session: "web-" + Math.floor(Math.random() * 1e6) }); };
    ws.onmessage = (m) => { for (const line of m.data.split("\n")) {
      if (!line.trim()) continue;
      let msg; try { msg = JSON.parse(line); } catch (e) { continue; }
      if (msg.req_id && pending.has(msg.req_id)) {
        const p = pending.get(msg.req_id); clearTimeout(p.timer); pending.delete(msg.req_id);
        p.resolve(msg);
      }
      onMsg(msg); } };
    ws.onclose = () => { onState && onState(false);
      if (!closed) { setTimeout(open, backoff); backoff = Math.min(backoff * 2, 30000); } };
    ws.onerror = () => ws.close();
  }
  function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }
  function request(cmd, payload, timeoutMs = 5000) {
    const req_id = "c" + (++seq);
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        pending.delete(req_id);
        resolve({ resp: "timeout", req_id });
        import("./components.js").then((m) => m.toast(`${cmd} 超时（${timeoutMs}ms 无响应）`, "err"));
      }, timeoutMs);
      pending.set(req_id, { resolve, timer });
      send({ cmd, req_id, payload });
    });
  }
  open();
  const pingTimer = setInterval(() => send({ t: "ping", seq: 0, ts: Date.now() }), 10000);
  return {
    send, request,
    close() { closed = true; clearInterval(pingTimer); ws && ws.close(); },
  };
}
