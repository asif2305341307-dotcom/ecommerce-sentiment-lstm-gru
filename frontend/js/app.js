(() => {
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const store = {
  get(k, d = "") { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} }
};
const ICON = {
  Positive: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg>',
  Negative: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12l7 7 7-7"/></svg>'
};

/* ------------------------------------------------------------ API */
const defaultBase = () => (location.protocol.startsWith("http") && location.port === "5000") ? location.origin : "http://127.0.0.1:5000";
const S = { base: store.get("apiBase") || defaultBase(), key: store.get("apiKey"), health: null, online: false, recent: [], last: null, explainModel: "LSTM" };
S.base = S.base.replace(/\/+$/, "");

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (S.key) headers["X-API-Key"] = S.key;
  if (opts.json) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  let res;
  try { res = await fetch(S.base + path, { method: opts.method || "GET", headers, body: opts.body }); }
  catch { throw new Error(`Can't reach the backend at ${S.base}. Start it with "python backend/app.py" or fix the address in Connect.`); }
  let data = {};
  try { data = await res.json(); } catch {}
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`);
  return data;
}

let toastT;
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove("show"), 3200); }
function busy(btn, on) { btn.classList.toggle("loading", on); btn.disabled = on; }

/* ------------------------------------------------------------ routing */
const ROUTES = ["analyze", "batch", "study", "connect"];
function route() {
  const r = (location.hash.replace(/^#\//, "") || "analyze");
  const name = ROUTES.includes(r) ? r : "analyze";
  $$(".page").forEach(p => p.hidden = p.dataset.page !== name);
  $$("[data-route]").forEach(a => a.toggleAttribute("aria-current", a.dataset.route === name) || (a.dataset.route !== name && a.removeAttribute("aria-current")));
  $$("[data-route]").forEach(a => a.dataset.route === name ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  document.title = `${name[0].toUpperCase() + name.slice(1)} · Polarity`;
  if (name === "study") renderStudy();
  if (name === "connect") renderConnect();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);

/* ------------------------------------------------------------ theme */
function applyTheme(t) { document.documentElement.dataset.theme = t; store.set("theme", t); rebuildCharts(); }
function currentTheme() { return document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
$("#themeBtn").addEventListener("click", () => applyTheme(currentTheme() === "dark" ? "light" : "dark"));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => rebuildCharts());

/* ------------------------------------------------------------ health */
async function checkHealth() {
  try { S.health = await api("/api/health"); S.online = true; }
  catch (e) { S.health = null; S.online = false; S.healthError = e.message; }
  paintStatus(); paintBanners(); if (!$("#page-connect").hidden) renderChecks();
}
function paintStatus() {
  const d = $("#statusDot"), t = $("#statusText");
  d.className = "dot";
  if (!S.online) { d.classList.add("bad"); t.textContent = "Backend offline"; return; }
  const h = S.health;
  if (h.status === "ready") { d.classList.add("ok"); t.textContent = "Models ready"; $("#statusPill").title = "Loaded: " + Object.keys(h.models).filter(k => h.models[k]).join(" + "); }
  else { d.classList.add("warn"); t.textContent = "Add model files"; }
}
function bannerHtml() {
  if (!S.online) return `<div><b>Backend is offline.</b> Start it with <code>python backend/app.py</code>, or set a Colab address in <a href="#/connect">Connect</a>.</div>`;
  if (S.health.status !== "ready") {
    if (S.health.tensorflow_error) return `<div><b>TensorFlow isn't installed.</b> Run <code>pip install tensorflow</code> and restart the backend.</div>`;
    return `<div><b>No trained models loaded yet.</b> Add your LSTM, GRU and tokenizer files in <a href="#/connect">Connect</a>.</div>`;
  }
  return "";
}
function paintBanners() {
  ["analyzeBanner", "batchBanner"].forEach(id => {
    const el = $("#" + id), h = bannerHtml();
    el.hidden = !h; el.innerHTML = h; el.classList.toggle("bad", !S.online);
  });
}
$("#statusPill").addEventListener("click", () => { location.hash = "#/connect"; });

/* ------------------------------------------------------------ analyze */
const input = $("#reviewInput");
input.addEventListener("input", () => { $("#charCount").textContent = `${input.value.length.toLocaleString()} / 10,000`; });
input.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); $("#composer").requestSubmit(); } });
$$("[data-sample]").forEach(b => b.addEventListener("click", () => { input.value = b.dataset.sample; input.dispatchEvent(new Event("input")); input.focus(); }));

$("#composer").addEventListener("submit", async e => {
  e.preventDefault();
  const text = input.value.trim();
  const btn = $("#analyzeBtn");
  if (!text) { toast("Write or paste a review first."); input.focus(); return; }
  busy(btn, true);
  try {
    const res = await api("/api/predict", { method: "POST", json: { text } });
    S.last = { text, res };
    showResult(res);
    addRecent(text, res);
    loadExplain(S.explainModel);
  } catch (err) { toast(err.message); if (/reach|offline/i.test(err.message)) checkHealth(); }
  finally { busy(btn, false); }
});

function showResult(res) {
  $("#resultEmpty").hidden = true; $("#resultBody").hidden = false;
  const kinds = ["LSTM", "GRU"].filter(k => res.models[k]);
  // pins: start at the centre, then slide to position
  ["LSTM", "GRU"].forEach(k => {
    const pin = $("#pin" + k); pin.hidden = !res.models[k];
    if (res.models[k]) { pin.style.left = "50%"; requestAnimationFrame(() => requestAnimationFrame(() => { pin.style.left = (res.models[k].positive_probability * 100) + "%"; })); }
  });
  const ps = kinds.map(k => `${k} ${pct(res.models[k].positive_probability)} positive`).join(", ");
  $("#track").setAttribute("aria-label", "Probability of positive sentiment: " + ps);
  const badge = $("#agreeBadge");
  badge.classList.toggle("split", res.agree === false);
  badge.textContent = res.agree === null ? "One model loaded" : res.agree ? "✓ Models agree" : "≠ Models disagree";
  $("#modelCards").innerHTML = kinds.map(k => {
    const m = res.models[k];
    return `<article class="mcard ${k}"><div class="mcard-top"><span class="mname"><i></i>${k}</span><span class="lat">${m.latency_ms} ms</span></div>
      <div class="verdict ${m.label}">${ICON[m.label]}<span>${m.label}</span></div>
      <div class="conf">${pct(m.confidence)} confident · P(positive) ${m.positive_probability.toFixed(3)}</div>
      <div class="meter" aria-hidden="true"><i style="width:0"></i></div></article>`;
  }).join("");
  requestAnimationFrame(() => requestAnimationFrame(() => $$("#modelCards .meter i").forEach((el, i) => el.style.width = pct(res.models[kinds[i]].confidence, 0))));
  $$("[data-explain]").forEach(b => b.hidden = !res.models[b.dataset.explain]);
  if (!res.models[S.explainModel]) S.explainModel = kinds[0];
  $$("[data-explain]").forEach(b => b.setAttribute("aria-selected", b.dataset.explain === S.explainModel));
  $("#whyText").innerHTML = '<div class="loading-lines"><i style="width:92%"></i><i style="width:78%"></i><i style="width:60%"></i></div>';
  $("#drivers").textContent = "";
  if (innerWidth < 980) $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
  if (res.truncated) toast("Review is longer than 200 words; only the first 200 are used, as in training.");
}

async function loadExplain(model) {
  if (!S.last) return;
  const snap = S.last;
  try {
    const r = await api("/api/explain", { method: "POST", json: { text: snap.text, model } });
    if (S.last !== snap || S.explainModel !== model) return;
    const max = Math.max(0.02, ...r.words.map(w => Math.abs(w.score)));
    $("#whyText").innerHTML = r.words.map(w => {
      const a = Math.min(1, Math.abs(w.score) / max);
      const dir = w.score >= 0 ? "pos" : "neg";
      const small = Math.abs(w.score) < 0.004;
      const strong = a > 0.6 && !small;
      const tip = small ? "negligible effect" : `${w.score > 0 ? "+" : ""}${(w.score * 100).toFixed(1)} pts toward ${w.score > 0 ? "positive" : "negative"}`;
      return small ? `<span class="w" title="${tip}">${esc(w.word)}</span>` : `<span class="w ${dir}${strong ? " strong" : ""}" style="--a:${a.toFixed(2)}" title="${tip}">${esc(w.word)}</span>`;
    }).join(" ");
    const top = [...r.words].sort((a, b) => Math.abs(b.score) - Math.abs(a.score)).slice(0, 3).filter(w => Math.abs(w.score) >= 0.004);
    $("#drivers").innerHTML = top.length ? "Biggest drivers: " + top.map(w => `<b>${esc(w.word)}</b> ${w.score > 0 ? "▲" : "▼"}`).join("  ·  ") : "No single word moves this verdict much.";
  } catch (err) { $("#whyText").textContent = err.message; }
}
$$("[data-explain]").forEach(b => b.addEventListener("click", () => {
  S.explainModel = b.dataset.explain;
  $$("[data-explain]").forEach(x => x.setAttribute("aria-selected", x === b));
  $("#whyText").innerHTML = '<div class="loading-lines"><i style="width:92%"></i><i style="width:78%"></i><i style="width:60%"></i></div>';
  loadExplain(S.explainModel);
}));

function addRecent(text, res) {
  S.recent.unshift({ text, res }); S.recent = S.recent.slice(0, 8);
  $("#recentWrap").hidden = false;
  $("#recentList").innerHTML = S.recent.map((r, i) => {
    const tags = ["LSTM", "GRU"].filter(k => r.res.models[k]).map(k => `<span class="tag ${r.res.models[k].label}">${k} ${r.res.models[k].label}</span>`).join(" ");
    return `<li><button type="button" data-i="${i}"><span class="rtxt">${esc(r.text)}</span>${tags}</button></li>`;
  }).join("");
}
$("#recentList").addEventListener("click", e => {
  const b = e.target.closest("button[data-i]"); if (!b) return;
  const r = S.recent[+b.dataset.i];
  input.value = r.text; input.dispatchEvent(new Event("input"));
  S.last = { text: r.text, res: r.res }; showResult(r.res); loadExplain(S.explainModel);
  window.scrollTo({ top: 0, behavior: "smooth" });
});

/* ------------------------------------------------------------ batch */
const B = { rows: [], file: null, table: null, out: [], texts: [] };
function parseCSV(txt) {
  const rows = []; let row = [], cur = "", q = false;
  for (let i = 0; i < txt.length; i++) {
    const c = txt[i];
    if (q) { if (c === '"') { if (txt[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"') q = true;
    else if (c === ",") { row.push(cur); cur = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && txt[i + 1] === "\n") i++; row.push(cur); cur = ""; if (row.some(x => x.trim() !== "")) rows.push(row); row = []; }
    else cur += c;
  }
  row.push(cur); if (row.some(x => x.trim() !== "")) rows.push(row);
  return rows;
}
function loadBatchFile(file) {
  if (!file) return;
  const rd = new FileReader();
  rd.onload = () => {
    const txt = String(rd.result).replace(/^﻿/, "");
    B.file = file.name;
    if (/\.csv$/i.test(file.name)) {
      const rows = parseCSV(txt);
      if (rows.length && rows[0].length > 1) {
        const header = rows[0].map(h => h.trim()), data = rows.slice(1);
        B.table = { header, data };
        const guess = header.findIndex(h => /review|text|content|comment|body|sentence/i.test(h));
        let best = guess; if (best < 0) { let m = -1; header.forEach((_, c) => { const avg = data.slice(0, 50).reduce((s, r) => s + (r[c] || "").length, 0); if (avg > m) { m = avg; best = c; } }); }
        $("#colSelect").innerHTML = header.map((h, i) => `<option value="${i}" ${i === best ? "selected" : ""}>${esc(h || "Column " + (i + 1))}</option>`).join("");
        $("#colPick").hidden = false;
        B.texts = data.map(r => r[best] || "");
      } else {
        B.table = null; $("#colPick").hidden = true;
        let t = rows.map(r => r[0] || ""); if (t.length && /^(review|reviews|text|content|comment|comments)$/i.test(t[0].trim())) t = t.slice(1);
        B.texts = t;
      }
    } else { B.table = null; $("#colPick").hidden = true; B.texts = txt.split(/\r?\n/).filter(l => l.trim()); }
    $("#batchDropTitle").textContent = file.name;
    $("#batchDropSub").textContent = `${B.texts.length.toLocaleString()} reviews found. Click to choose another file.`;
  };
  rd.readAsText(file);
}
$("#batchFile").addEventListener("change", e => loadBatchFile(e.target.files[0]));
$("#colSelect").addEventListener("change", e => {
  const c = +e.target.value; B.texts = B.table.data.map(r => r[c] || "");
  $("#batchDropSub").textContent = `${B.texts.length.toLocaleString()} reviews in “${B.table.header[c]}”.`;
});
const drop = $("#batchDrop");
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => loadBatchFile(e.dataTransfer.files[0]));

$("#batchRun").addEventListener("click", async () => {
  const pasted = $("#batchPaste").value.split(/\r?\n/).filter(l => l.trim());
  let texts = pasted.length ? pasted : B.texts;
  texts = texts.map(t => t.trim()).filter(Boolean);
  if (!texts.length) { toast("Add a file or paste some reviews first."); return; }
  const capped = texts.length > 1000; texts = texts.slice(0, 1000);
  const btn = $("#batchRun"), bar = $("#batchProgress"); busy(btn, true); bar.hidden = false; bar.firstElementChild.style.width = "0";
  const out = [];
  try {
    for (let i = 0; i < texts.length; i += 100) {
      const r = await api("/api/batch", { method: "POST", json: { texts: texts.slice(i, i + 100) } });
      out.push(...r.results); bar.firstElementChild.style.width = Math.round(Math.min(100, (i + 100) / texts.length * 100)) + "%";
    }
    B.texts_run = texts; B.out = out; renderBatch(capped);
  } catch (err) { toast(err.message); }
  finally { busy(btn, false); setTimeout(() => bar.hidden = true, 500); }
});
let batchFilter = "all";
function renderBatch(capped) {
  const rows = B.out, n = rows.length;
  const ok = rows.filter(r => r.LSTM && r.GRU);
  const posL = rows.filter(r => r.LSTM?.label === "Positive").length, posG = rows.filter(r => r.GRU?.label === "Positive").length;
  const agree = ok.filter(r => r.LSTM.label === r.GRU.label).length;
  const skipped = rows.filter(r => r.error).length;
  $("#batchOut").hidden = false;
  $("#batchSummary").innerHTML = [
    ["Reviews scored", n.toLocaleString(), skipped ? `${skipped} skipped (empty)` : "all scored"],
    ["LSTM says positive", pct(posL / Math.max(1, n - skipped), 0), `${posL.toLocaleString()} of ${(n - skipped).toLocaleString()}`],
    ["GRU says positive", pct(posG / Math.max(1, n - skipped), 0), `${posG.toLocaleString()} of ${(n - skipped).toLocaleString()}`],
    ["Models agree", ok.length ? pct(agree / ok.length, 1) : "–", `${(ok.length - agree).toLocaleString()} ${ok.length - agree === 1 ? 'review differs' : 'reviews differ'}`]
  ].map(([k, v, d]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
  $("#batchNote").textContent = (capped ? "Only the first 1,000 reviews were scored. " : "") + "The table shows up to 200 rows; the download has all of them.";
  drawBatchTable();
}
function drawBatchTable() {
  const cell = m => m ? `<span class="pill ${m.label}">${ICON[m.label].replace("<svg", '<svg width="14" height="14" style="fill:none;stroke:currentColor;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round"')}${m.label} <small>${pct(m.confidence, 0)}</small></span>` : "–";
  let idx = B.out.map((r, i) => i);
  if (batchFilter === "diff") idx = idx.filter(i => B.out[i].LSTM && B.out[i].GRU && B.out[i].LSTM.label !== B.out[i].GRU.label);
  const body = idx.slice(0, 200).map(i => {
    const r = B.out[i], t = B.texts_run[i];
    const ag = r.LSTM && r.GRU ? (r.LSTM.label === r.GRU.label ? "Yes" : "No") : "–";
    return `<tr><td class="rv">${esc(t.length > 220 ? t.slice(0, 220) + "…" : t)}</td><td>${r.error ? esc(r.error) : cell(r.LSTM)}</td><td>${r.error ? "" : cell(r.GRU)}</td><td>${ag}</td></tr>`;
  }).join("");
  $("#batchTable tbody").innerHTML = body || `<tr><td colspan="4" class="muted">No rows to show.</td></tr>`;
}
$$("[data-filter]").forEach(b => b.addEventListener("click", () => {
  batchFilter = b.dataset.filter; $$("[data-filter]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawBatchTable();
}));
$("#batchDownload").addEventListener("click", () => {
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = ["review,lstm_label,lstm_p_positive,gru_label,gru_p_positive,agree"];
  B.out.forEach((r, i) => lines.push([q(B.texts_run[i]), r.LSTM?.label ?? "", r.LSTM?.positive_probability ?? "", r.GRU?.label ?? "", r.GRU?.positive_probability ?? "", r.LSTM && r.GRU ? (r.LSTM.label === r.GRU.label) : ""].join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" })); a.download = "sentiment_predictions.csv"; a.click(); URL.revokeObjectURL(a.href);
});

/* ------------------------------------------------------------ study */
const D = window.STUDY;
let charts = {}, curveMetric = "val_loss", studyDrawn = false;
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
function renderStudy() {
  if (!studyDrawn) {
    studyDrawn = true;
    const m = D.metrics;
    $("#studyLede").textContent = `Two bidirectional recurrent networks, identical except for one layer, trained once each on ${D.data.train.toLocaleString()} Amazon reviews and scored on ${D.data.test.toLocaleString()} unseen ones. ${D.authors.join(" and ")}, ${D.university}.`;
    const rows = [["Accuracy", "accuracy", 4, 1], ["Precision", "precision", 4, 1], ["Recall", "recall", 4, 1], ["F1-score", "f1", 4, 1], ["Training time (s)", "time", 1, -1], ["Parameters", "params", 0, -1]];
    $("#metricTable").className = "table compare";
    $("#metricTable").innerHTML = `<thead><tr><th>Metric</th><th><span class="mname" style="--c:var(--lstm)"><i style="background:var(--lstm)"></i>LSTM</span></th><th><span class="mname"><i style="background:var(--gru)"></i>GRU</span></th><th>Difference</th></tr></thead><tbody>` +
      rows.map(([lab, k, dp, dir]) => {
        const a = m.LSTM[k], b = m.GRU[k], better = (a - b) * dir > 0 ? "L" : "G";
        const f = v => k === "params" ? v.toLocaleString() : v.toFixed(dp);
        const diff = k === "time" ? `GRU ${(a - b).toFixed(1)} s faster` : k === "params" ? `GRU ${(a - b).toLocaleString()} fewer` : `${a > b ? "LSTM" : "GRU"} +${(Math.abs(a - b) * 100).toFixed(2)} pts`;
        return `<tr><td>${lab}</td><td class="${better === "L" && dir === 1 || (dir === -1 && better === "L") ? "best" : ""}">${f(a)}</td><td class="${better === "G" ? "best" : ""}">${f(b)}</td><td>${diff}</td></tr>`;
      }).join("") + `</tbody>`;
    // confusion matrices
    $("#confusions").innerHTML = ["LSTM", "GRU"].map(k => {
      const c = D.confusion[k], max = Math.max(...c.flat()), cv = k === "LSTM" ? "var(--lstm)" : "var(--gru)";
      const cell = (v, l, bad) => `<div class="cm-cell" style="--c:${cv};--a:${bad ? 0.25 + 0.75 * v / max * 0.55 : v / max}"><b>${v.toLocaleString()}</b><small>${l}</small></div>`;
      return `<div class="cm"><h3><i style="background:${cv}"></i>${k} · ${(c[0][1] + c[1][0]).toLocaleString()} errors</h3>
        <div class="cm-grid"><span></span><span>Predicted negative</span><span>Predicted positive</span>
        <span>Actual<br>negative</span>${cell(c[0][0], "correct")}${cell(c[0][1], "false positive", true)}
        <span>Actual<br>positive</span>${cell(c[1][0], "false negative", true)}${cell(c[1][1], "correct")}</div></div>`;
    }).join("");
    const mc = D.mcnemar, tot = mc.lstmOnly + mc.gruOnly;
    $("#mcnemar").innerHTML = `<div class="mcn-bar" role="img" aria-label="LSTM only correct ${mc.lstmOnly}, GRU only correct ${mc.gruOnly}"><span class="a" style="flex:${mc.lstmOnly}">${mc.lstmOnly}</span><span class="b" style="flex:${mc.gruOnly}">${mc.gruOnly}</span></div>
      <p><b>${mc.lstmOnly}</b> reviews only LSTM got right, <b>${mc.gruOnly}</b> only GRU. Out of ${tot} disagreements, p = <b>${mc.p}</b>, below 0.05, so the accuracy gap is unlikely to be chance on this test set.</p>
      <p class="fine">It does not cover training randomness. Each model was trained once, so repeat with several seeds before declaring a winner.</p>`;
    $("#layerTable").innerHTML = `<thead><tr><th>Layer</th><th class="num">LSTM</th><th class="num">GRU</th></tr></thead><tbody>` +
      D.layers.map(l => `<tr><td>${l[0]}</td><td class="num">${l[1].toLocaleString()}</td><td class="num">${l[2].toLocaleString()}</td></tr>`).join("") +
      `<tr><td><b>Total</b></td><td class="num"><b>${m.LSTM.params.toLocaleString()}</b></td><td class="num"><b>${m.GRU.params.toLocaleString()}</b></td></tr></tbody>`;
    $("#pipeline").innerHTML = D.pipeline.map(p => `<li><b>${p[0]}</b>${p[1]}</li>`).join("");
    $("#limits").innerHTML = D.limitations.map(l => `<li>${l}</li>`).join("");
    $$("[data-curve]").forEach(b => b.addEventListener("click", () => { curveMetric = b.dataset.curve; $$("[data-curve]").forEach(x => x.setAttribute("aria-pressed", x === b)); drawCurve(); }));
  }
  rebuildCharts();
}
function chartBase() {
  const ink = css("--ink-2"), grid = css("--line");
  Chart.defaults.font.family = css("--f-body").split(",")[0].replace(/"/g, "") + ", system-ui, sans-serif";
  Chart.defaults.color = ink;
  return { ink, grid };
}
function rebuildCharts() {
  if (!studyDrawn || $("#page-study").hidden) return;
  Object.values(charts).forEach(c => c.destroy()); charts = {};
  const { grid } = chartBase();
  const m = D.metrics, cL = css("--lstm"), cG = css("--gru");
  charts.metric = new Chart($("#metricChart"), {
    type: "bar",
    data: { labels: ["Accuracy", "Precision", "Recall", "F1-score"], datasets: [
      { label: "LSTM", data: ["accuracy", "precision", "recall", "f1"].map(k => m.LSTM[k]), backgroundColor: cL, borderRadius: 4, borderSkipped: "bottom", borderColor: css("--surface"), borderWidth: 2 },
      { label: "GRU", data: ["accuracy", "precision", "recall", "f1"].map(k => m.GRU[k]), backgroundColor: cG, borderRadius: 4, borderSkipped: "bottom", borderColor: css("--surface"), borderWidth: 2 }] },
    options: { maintainAspectRatio: false, barPercentage: .78, categoryPercentage: .7,
      scales: { y: { min: 0, max: 1, grid: { color: grid }, border: { display: false }, ticks: { callback: v => v.toFixed(1) } }, x: { grid: { display: false }, border: { color: grid } } },
      plugins: { legend: { position: "top", align: "end", labels: { usePointStyle: true, boxWidth: 8 } }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y.toFixed(4)}` } } } }
  });
  drawCurve();
}
function drawCurve() {
  if (charts.curve) charts.curve.destroy();
  const { grid } = chartBase(), h = D.history, lab = { val_loss: "Validation loss", val_acc: "Validation accuracy", acc: "Training accuracy" }[curveMetric];
  const mk = (k, c) => ({ label: k, data: h[k][curveMetric], borderColor: c, backgroundColor: c, borderWidth: 2.5, pointRadius: 5, pointHoverRadius: 7, pointBorderColor: css("--surface"), pointBorderWidth: 2, tension: .25 });
  charts.curve = new Chart($("#curveChart"), {
    type: "line", data: { labels: ["1", "2", "3", "4"], datasets: [mk("LSTM", css("--lstm")), mk("GRU", css("--gru"))] },
    options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: { x: { title: { display: true, text: "Epoch" }, grid: { display: false }, border: { color: grid } }, y: { title: { display: true, text: lab }, grid: { color: grid }, border: { display: false } } },
      plugins: { legend: { position: "top", align: "end", labels: { usePointStyle: true, boxWidth: 8 } }, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y.toFixed(4)}` } } } }
  });
}

/* ------------------------------------------------------------ connect */
function renderConnect() { $("#apiUrl").value = S.base; $("#apiKey").value = S.key; renderChecks(); }
function renderChecks() {
  const h = S.health, li = (ok, t, d = "") => `<li><span class="ic ${ok ? "ok" : "bad"}">${ok ? "✓" : "!"}</span><div>${t}${d ? `<small>${d}</small>` : ""}</div></li>`;
  if (!S.online) { $("#checks").innerHTML = li(false, "Backend not reachable", esc(S.healthError || "")); return; }
  $("#checks").innerHTML = li(true, "Backend reachable", esc(S.base)) +
    li(h.tensorflow, "TensorFlow", h.tensorflow ? "version " + h.tensorflow_version : esc(h.tensorflow_error || "not installed — pip install tensorflow")) +
    li(h.models.LSTM, "LSTM model", esc(h.files.LSTM || h.errors.LSTM || "not loaded")) +
    li(h.models.GRU, "GRU model", esc(h.files.GRU || h.errors.GRU || "not loaded")) +
    li(h.tokenizer, "Tokenizer", esc(h.files.tokenizer || h.errors.tokenizer || "not loaded"));
}
$("#saveApi").addEventListener("click", async () => {
  S.base = ($("#apiUrl").value.trim() || defaultBase()).replace(/\/+$/, ""); S.key = $("#apiKey").value.trim();
  store.set("apiBase", S.base); store.set("apiKey", S.key);
  await checkHealth(); toast(S.online ? "Connected." : "Could not connect.");
});
[["fLstm", "nLstm"], ["fGru", "nGru"], ["fTok", "nTok"]].forEach(([f, n]) => $("#" + f).addEventListener("change", e => {
  const file = e.target.files[0]; if (file) { $("#" + n).textContent = `${file.name} (${(file.size / 1048576).toFixed(1)} MB)`; $("#" + n).parentElement.classList.add("has"); }
}));
$("#uploadForm").addEventListener("submit", async e => {
  e.preventDefault();
  const fd = new FormData(), pairs = [["lstm", "fLstm"], ["gru", "fGru"], ["tokenizer", "fTok"]];
  let n = 0; pairs.forEach(([k, id]) => { const f = $("#" + id).files[0]; if (f) { fd.append(k, f); n++; } });
  const msg = $("#uploadMsg"), btn = $("#uploadBtn");
  if (!n) { msg.textContent = "Choose at least one file first."; return; }
  busy(btn, true); msg.textContent = "Uploading and loading models. This can take a minute…";
  try {
    S.health = await api("/api/models/upload", { method: "POST", body: fd }); S.online = true;
    paintStatus(); paintBanners(); renderChecks();
    const errs = Object.values(S.health.errors || {});
    msg.textContent = errs.length ? errs.join(" ") : (S.health.status === "ready" ? "Models loaded. Open Analyze to try them." : "Saved. Add the remaining files to finish.");
    toast(errs.length ? "Some files failed to load." : "Files loaded.");
  } catch (err) { msg.textContent = err.message; }
  finally { busy(btn, false); }
});
$$("[data-copy]").forEach(b => b.addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("#" + b.dataset.copy).textContent); b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1500); }
  catch { toast("Select the code and copy it manually."); }
}));

/* ------------------------------------------------------------ boot */
$("#tabbar").innerHTML = $$("#nav a").map(a => `<a href="${a.getAttribute("href")}" data-route="${a.dataset.route}">${a.querySelector("svg").outerHTML}<span>${a.querySelector("span").textContent}</span></a>`).join("") +
  `<button type="button" id="themeBtn2" aria-label="Toggle dark mode"><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z"/></svg><span>Theme</span></button>`;
$("#themeBtn2").addEventListener("click", () => applyTheme(currentTheme() === "dark" ? "light" : "dark"));
(async () => {
  // If this page is served by the Flask backend itself, use that origin automatically.
  if (!store.get("apiBase") && location.protocol.startsWith("http")) {
    try { const r = await fetch(location.origin + "/api/health"); if (r.ok) S.base = location.origin; } catch {}
  }
  route(); checkHealth(); setInterval(checkHealth, 20000);
})();
})();
