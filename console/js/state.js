/* state.js — 中心 store：snapshot、事件 ring（LOG=2000 / PLOT=7200）、订阅 */
export const RING_PLOT = 7200, RING_LOG = 2000;

export function createStore() {
  let snapshot = null;
  const logs = [];
  const rings = { bw: [] };   // t → {ewma, burst, passive}
  const subs = [];
  function emit() { for (const fn of subs) fn(); }
  return {
    get snapshot() { return snapshot; },
    setSnapshot(s) { snapshot = s; emit(); },
    pushEvent(ev) { emit(); },
    ring(key, t, v) {
      const r = rings[key] = rings[key] || [];
      r.push([t, v]);
      if (r.length > RING_PLOT) r.splice(0, r.length - RING_PLOT);
      emit();
    },
    log(entry) {
      logs.push(entry);
      if (logs.length > RING_LOG) logs.splice(0, logs.length - RING_LOG);
      emit();
    },
    logs, rings,
    subscribe(fn) { subs.push(fn); },
  };
}
