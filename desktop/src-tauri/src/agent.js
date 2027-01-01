// Compass browser agent helper. Runs inside pages opened in the Compass Browser window so Compass can read the page,
// list what can be clicked, click, type and scroll when the user asks. It never types into password fields.
(function () {
  if (window.__compassAgent) return;
  const Q = 'a[href], button, input:not([type=hidden]), textarea, select, summary, [role=button], [role=link], [role=tab], [role=menuitem], [contenteditable=""], [contenteditable=true]';
  const visible = e => { const r = e.getBoundingClientRect(), s = getComputedStyle(e); return r.width > 2 && r.height > 2 && s.visibility !== "hidden" && s.display !== "none" && +s.opacity !== 0; };
  const clean = s => String(s || "").replace(/\s+/g, " ").trim();
  const isBox = e => /^(input|textarea|select)$/i.test(e.tagName);
  // a box is named by its label or hint, never by what's typed in it (that could be private)
  const label = e => clean(e.getAttribute("aria-label") || (isBox(e) ? ((e.labels && e.labels[0] && e.labels[0].innerText) || e.getAttribute("placeholder") || (e.type === "submit" || e.type === "button" ? e.value : "")) : (e.innerText || e.value)) || e.getAttribute("placeholder") || e.getAttribute("title") || e.getAttribute("alt") || e.getAttribute("name") || (e.querySelector && e.querySelector("img[alt]") ? e.querySelector("img[alt]").alt : "")).slice(0, 80);
  let list = [];
  const elements = () => (list = [...document.querySelectorAll(Q)].filter(visible).slice(0, 150));
  const kind = e => e.tagName === "A" ? "link" : e.tagName === "INPUT" ? (e.type || "text") + " box" : e.tagName === "TEXTAREA" ? "text box" : e.tagName === "SELECT" ? "list" : "button";
  const isField = e => e && (e.tagName === "TEXTAREA" || (e.tagName === "INPUT" && !/^(button|submit|reset|checkbox|radio|file|image|range|color|hidden)$/i.test(e.type)) || e.isContentEditable);
  function pick(args, fields) {
    if (!list.length) elements();
    if (args.n) return list[args.n - 1] || null;
    const want = clean(args.text).toLowerCase(); if (!want) return null;
    let best = null, score = 0;
    for (const e of (fields ? [...document.querySelectorAll("input, textarea, [contenteditable]")].filter(visible) : elements())) {
      if (fields && !isField(e)) continue;
      const l = (label(e) + " " + (e.getAttribute("placeholder") || "") + " " + (e.getAttribute("name") || "") + " " + (e.id || "")).toLowerCase();
      const s = l === want ? 3 : l.startsWith(want) ? 2 : l.includes(want) ? 1 : 0;
      if (s > score) { score = s; best = e; }
    }
    return best;
  }
  function setValue(e, text) {
    e.focus();
    if (e.isContentEditable) { e.textContent = text; }
    else { const proto = e.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype; Object.getOwnPropertyDescriptor(proto, "value").set.call(e, text); }
    e.dispatchEvent(new Event("input", { bubbles: true })); e.dispatchEvent(new Event("change", { bubbles: true }));
  }
  function mark() {
    document.querySelectorAll(".__compass_tag").forEach(x => x.remove());
    list.forEach((e, i) => { const r = e.getBoundingClientRect(); if (r.bottom < 0 || r.top > innerHeight) return; const t = document.createElement("div"); t.className = "__compass_tag"; t.textContent = i + 1;
      t.style.cssText = `position:fixed;left:${Math.max(0, r.left - 4)}px;top:${Math.max(0, r.top - 4)}px;z-index:2147483647;background:#000;color:#fff;font:600 11px/1 system-ui;padding:2px 4px;border-radius:4px;pointer-events:none;border:1px solid #fff`; document.body.appendChild(t); });
    setTimeout(() => document.querySelectorAll(".__compass_tag").forEach(x => x.remove()), 15000);
  }
  function report(id, data) {
    const payload = { id: String(id), data: JSON.stringify(data) };
    try { window.__TAURI_INTERNALS__.invoke("agent_result", payload); } catch (err) { console.warn("Compass agent: could not report", err); }
  }
  function run(id, action, argsJson) {
    let data, args = {};
    try { args = JSON.parse(argsJson || "{}"); } catch {}
    try {
      switch (action) {
        case "read": {
          const main = document.querySelector("main, article, [role=main]") || document.body;
          data = { title: document.title, url: location.href, text: clean(main.innerText).slice(0, 30000) };
          break;
        }
        case "list": {
          elements(); mark();
          data = { url: location.href, title: document.title, items: list.map((e, i) => ({ n: i + 1, kind: kind(e), label: label(e) || "(no label)" })).filter(x => x.label !== "(no label)" || /box|list/.test(x.kind)).slice(0, 60) };
          break;
        }
        case "click": {
          const e = pick(args); if (!e) { data = { error: "I couldn't find that on the page. Say \"what can I click\" to see a numbered list." }; break; }
          const l = label(e);
          if (args.check && /\b(buy|pay|place order|checkout|purchase|delete|remove|send|submit|confirm|transfer|book now|subscribe|sign out|log out)\b/i.test(l)) { data = { confirm: l }; break; }
          e.scrollIntoView({ block: "center" }); e.click(); data = { clicked: l || kind(e) };
          break;
        }
        case "type": {
          let e = args.field ? pick({ text: args.field }, true) : (isField(document.activeElement) ? document.activeElement : [...document.querySelectorAll("input, textarea, [contenteditable]")].filter(visible).find(isField));
          if (!e) { data = { error: "I couldn't find a box to type into." }; break; }
          if (e.type === "password" || /pass(word|code)|otp|pin|cvv|card number/i.test(label(e) + " " + (e.name || "") + " " + (e.autocomplete || ""))) { data = { error: "I don't type into password, PIN, OTP or card boxes. Please type that yourself." }; break; }
          setValue(e, args.text || "");
          if (args.submit) { const f = e.form; if (f && f.requestSubmit) f.requestSubmit(); else e.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, bubbles: true })); }
          data = { typed: args.text, into: label(e) || kind(e), submitted: !!args.submit };
          break;
        }
        case "scroll": { const dir = args.dir === "up" ? -1 : 1; if (args.dir === "top") scrollTo(0, 0); else if (args.dir === "bottom") scrollTo(0, document.body.scrollHeight); else scrollBy(0, dir * innerHeight * 0.85); data = { scrolled: args.dir || "down" }; break; }
        case "find": {
          const t = clean(document.body.innerText), w = clean(args.text).toLowerCase(); let i = t.toLowerCase().indexOf(w), n = 0, snips = [];
          while (i >= 0 && n < 50) { n++; if (snips.length < 3) snips.push(t.slice(Math.max(0, i - 80), i + w.length + 80)); i = t.toLowerCase().indexOf(w, i + w.length); }
          if (window.find) { try { window.find(args.text); } catch {} }
          data = { count: n, snippets: snips };
          break;
        }
        default: data = { error: "Unknown action" };
      }
    } catch (err) { data = { error: err.message }; }
    report(id, data);
  }
  window.__compassAgent = { run };
})();
