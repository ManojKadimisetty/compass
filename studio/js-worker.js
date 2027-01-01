// Runs JavaScript in this worker: no access to the page, your chats or your storage. Stop ends the worker.
const show = a => { if (typeof a === "string") return a; if (a === undefined) return "undefined"; if (typeof a === "function") return String(a); try { const s = JSON.stringify(a); return s && s.length > 80 ? JSON.stringify(a, null, 2) : s; } catch { return String(a); } };
const send = (type, args) => postMessage({ type, text: args.map(show).join(" ") + "\n" });
self.console = { log: (...a) => send("out", a), info: (...a) => send("out", a), warn: (...a) => send("err", a), error: (...a) => send("err", a), table: (...a) => send("out", a) };
onmessage = async e => {
  const { code, stdin } = e.data; const lines = String(stdin || "").split("\n"); let i = 0;
  self.input = () => (i < lines.length ? lines[i++] : null);   // same idea as Python's input(): reads the Input box line by line
  const t0 = performance.now();
  try { const r = await (0, eval)(`(async () => {\n${code}\n})()`); if (r !== undefined) send("out", [r]); postMessage({ type: "done", ms: Math.round(performance.now() - t0) }); }
  catch (err) { const m = String(err && err.stack || "").match(/<anonymous>:(\d+):(\d+)/); postMessage({ type: "err", text: `${err && err.name ? err.name + ": " + err.message : String(err)}${m ? ` (line ${m[1] - 1})` : ""}\n` }); postMessage({ type: "done", ms: Math.round(performance.now() - t0), failed: true }); }
};
postMessage({ type: "ready" });
