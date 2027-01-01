// Runs Python with Pyodide inside this worker, so a long or endless program never freezes the page (Stop ends the worker).
importScripts("pyodide/pyodide.js");
let py = null;
const ready = (async () => {
  py = await loadPyodide({ indexURL: new URL("pyodide/", self.location.href).href, stdout: t => postMessage({ type: "out", text: t + "\n" }), stderr: t => postMessage({ type: "err", text: t + "\n" }) });
  postMessage({ type: "ready", version: py.version });
})().catch(e => postMessage({ type: "fatal", text: String(e) }));
onmessage = async e => {
  const { code, stdin } = e.data;
  await ready; if (!py) return;
  const lines = String(stdin || "").split("\n"); let i = 0;
  py.setStdin({ stdin: () => (i < lines.length ? lines[i++] : null), isatty: false });   // input() reads the Input box line by line
  const t0 = performance.now();
  try {
    const r = await py.runPythonAsync(code);
    if (r !== undefined && r !== null) postMessage({ type: "out", text: String(r) + "\n" });
    postMessage({ type: "done", ms: Math.round(performance.now() - t0) });
  } catch (err) {
    const msg = String(err.message || err).split("\n").filter(l => !/File "\/lib\/python|_pyodide|^\s*\^+\s*$/.test(l) || /line \d+, in <module>/.test(l));
    postMessage({ type: "err", text: msg.join("\n").replace(/File "<exec>"/g, "Your code") + "\n" });
    postMessage({ type: "done", ms: Math.round(performance.now() - t0), failed: true });
  }
};
