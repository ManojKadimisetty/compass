// Runs JavaScript in this worker: no access to the page, your chats or your storage. Stop ends the worker.
const send = (type, args) => postMessage({ type, text: args.map(a => { try { return typeof a === "string" ? a : JSON.stringify(a, null, 2); } catch { return String(a); } }).join(" ") + "\n" });
self.console = { log: (...a) => send("out", a), info: (...a) => send("out", a), warn: (...a) => send("err", a), error: (...a) => send("err", a), table: (...a) => send("out", a) };
onmessage = async e => {
  const { code, stdin } = e.data; const lines = String(stdin || "").split("\n"); let i = 0;
  self.input = () => (i < lines.length ? lines[i++] : null);   // same idea as Python's input(): reads the Input box line by line
  const t0 = performance.now();
  try { const r = await (0, eval)(`(async () => {\n${code}\n})()`); if (r !== undefined) send("out", [r]); postMessage({ type: "done", ms: Math.round(performance.now() - t0) }); }
  catch (err) { postMessage({ type: "err", text: (err && err.stack ? err.stack.split("\n").slice(0, 3).join("\n") : String(err)) + "\n" }); postMessage({ type: "done", ms: Math.round(performance.now() - t0), failed: true }); }
};
postMessage({ type: "ready" });
