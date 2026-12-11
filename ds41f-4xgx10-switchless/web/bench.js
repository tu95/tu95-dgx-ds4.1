"use strict";
/* Built-in sparkDash-inspired Decode & Prefill Benchmark Runner for tu95-dgx-ds4.1.
   Streams live progress over a single POST /api/bench SSE connection while the C++20 server
   submits true concurrent batches (bypassing browser HTTP/1.1 connection caps
   and pre-warming KV slots cleanly when startCtx > 0), keeping hero charts & Slots live. */
(function () {
  const STORAGE_KEY = "ds41f-bench-history-v1";
  const MAX_HISTORY = 20;

  const CONCURRENCY_OPTIONS = [1, 2, 4, 6, 8, 12, 16];
  const PREFILL_SIZES_DEFAULT = [4096, 16384, 65536, 131072, 262144, 524288];
  const START_CTX_PRESETS = [0, 4096, 16384, 65536, 131072, 262144];

  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
  const t = (k, p) => (window.BTI18N ? window.BTI18N.t(k, p) : k);

  function fmtSize(n) {
    if (!n) return t("bench.empty");
    if (n >= 1048576) return `${+(n / 1048576).toFixed(1)}M`;
    if (n >= 1024) return `${Math.round(n / 1024)}K`;
    return String(n);
  }

  function parseSize(raw, maxCtx) {
    const m = /^(\d+(?:\.\d+)?)\s*([km])?$/i.exec(String(raw || "").trim());
    if (!m) return null;
    const u = (m[2] || "").toLowerCase();
    const n = Math.round(Number(m[1]) * (u === "m" ? 1048576 : u === "k" ? 1024 : 1));
    if (!Number.isFinite(n) || n < 256 || n > maxCtx) return null;
    return n;
  }

  function fmtTtft(ms) {
    if (!Number.isFinite(ms) || ms <= 0) return "-";
    return ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`;
  }

  function fmtTime(ts) {
    const d = new Date(ts);
    const p2 = x => String(x).padStart(2, "0");
    return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`;
  }

  function authHeaders() {
    let k = "";
    try { k = sessionStorage.getItem("basalt.key") || ""; } catch (_) {}
    return {
      "Content-Type": "application/json",
      ...(k ? { Authorization: `Bearer ${k}` } : {}),
    };
  }

  function loadHistory() {
    try {
      const arr = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      return Array.isArray(arr) ? arr : [];
    } catch (_) {
      return [];
    }
  }

  function saveHistory(arr) {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(arr.slice(0, MAX_HISTORY))); } catch (_) {}
  }

  const state = {
    mounted: false,
    root: null,
    serverModel: "deepseek-v4.1-flash",
    maxSlots: 16,
    maxContext: 1048576,

    mode: "decode", // "decode" | "prefill"
    // Decode config
    concurrency: [1, 4, 8, 16],
    promptType: "code", // "code" | "structured" | "prose" | "json"
    maxTokens: 256,
    temperature: 0,
    thinking: false,
    startCtx: 0,
    flushCache: true,

    // Prefill config
    prefillOptions: [...PREFILL_SIZES_DEFAULT],
    prefillSizes: [4096, 16384, 65536],

    // Active / displayed run
    running: false,
    abortCtrl: null,
    statusText: "",
    liveText: "",
    progressPct: 0,
    activeJob: null,
    history: loadHistory(),
    copiedUntil: 0,
  };

  if (state.history.length && !state.activeJob) {
    state.activeJob = state.history[0];
  }

  async function runServerBench(payload, job, ctrl) {
    const res = await fetch("api/bench", {
      method: "POST",
      headers: { ...authHeaders(), Accept: "text/event-stream" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!res.ok || !res.body) {
      let msg = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        if (res.status === 409 || j.error?.code === "bench_busy") {
          msg = t("bench.busy");
        } else if (j.error?.message) {
          msg = j.error.message;
        }
      } catch (_) {
        if (res.status === 409) msg = t("bench.busy");
      }
      throw new Error(msg);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let doneStatus = null;

    const handleFrame = frame => {
      let evName = "message";
      const dataLines = [];
      for (const line of frame.split("\n")) {
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          evName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) return;
      let obj;
      try { obj = JSON.parse(dataLines.join("\n")); } catch (_) { return; }

      if (evName === "status") {
        if (typeof obj.progressPct === "number") state.progressPct = obj.progressPct;
        const label = obj.label || "";
        if (obj.phase === "flushing") {
          state.statusText = t("bench.flushing");
        } else if (obj.phase === "sizing") {
          state.statusText = t("bench.sizing", { label });
        } else if (obj.phase === "warming") {
          state.statusText = t("bench.warming", { label });
        } else if (obj.phase === "running") {
          state.statusText = t("bench.runningWave", {
            label,
            done: (obj.index || 0) + 1,
            total: obj.total || 1,
          });
        }
        if (obj.liveRate > 0) {
          state.liveText = t("bench.liveAgg", {
            rate: Number(obj.liveRate).toFixed(1),
            toks: obj.liveToks || 0,
          });
        } else if (obj.elapsedSec > 0) {
          state.liveText = `${label} · ${Number(obj.elapsedSec).toFixed(1)}s`;
        } else {
          state.liveText = "";
        }
        renderResultsOnly();
      } else if (evName === "result") {
        job.results.push(obj);
        if (typeof obj.progressPct === "number") state.progressPct = obj.progressPct;
        state.liveText = "";
        renderResultsOnly();
      } else if (evName === "done") {
        doneStatus = obj.status || "completed";
        if (obj.error) job.error = obj.error;
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        pending += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let idx;
        while ((idx = pending.indexOf("\n\n")) >= 0) {
          const frame = pending.slice(0, idx);
          pending = pending.slice(idx + 2);
          if (frame.trim()) handleFrame(frame);
        }
      }
      if (pending.trim()) handleFrame(pending);
    } finally {
      try { await reader.cancel(); } catch (_) {}
      reader.releaseLock();
    }
    return doneStatus;
  }

  async function startDecodeRun() {
    const levels = [...state.concurrency].sort((a, b) => a - b);
    if (!levels.length) return;
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    state.running = true;
    state.progressPct = 0;

    const job = {
      id: `dec-${Date.now()}`,
      kind: "decode",
      model: state.serverModel,
      startedAt: Date.now(),
      status: "running",
      config: {
        concurrency: levels,
        promptType: state.promptType,
        maxTokens: state.maxTokens,
        temperature: state.temperature,
        thinking: state.thinking,
        startCtx: state.startCtx,
      },
      results: [],
    };
    state.activeJob = job;
    render();

    try {
      const doneStatus = await runServerBench({
        mode: "decode",
        concurrency: levels,
        prompt_type: state.promptType,
        max_tokens: state.maxTokens,
        temperature: state.temperature,
        thinking: state.thinking,
        start_ctx: state.startCtx,
        flush_cache: state.flushCache,
      }, job, ctrl);
      job.status = ctrl.signal.aborted ? "cancelled" : (doneStatus || "completed");
    } catch (e) {
      job.status = ctrl.signal.aborted ? "cancelled" : "failed";
      job.error = String(e?.message || e);
    } finally {
      job.finishedAt = Date.now();
      state.running = false;
      state.abortCtrl = null;
      state.statusText = "";
      state.liveText = "";
      if (job.results.length) {
        state.history = [job, ...state.history.filter(x => x.id !== job.id)].slice(0, MAX_HISTORY);
        saveHistory(state.history);
      }
      render();
    }
  }

  async function startPrefillRun() {
    const sizes = [...state.prefillSizes].filter(n => n <= state.maxContext).sort((a, b) => a - b);
    if (!sizes.length) return;
    const ctrl = new AbortController();
    state.abortCtrl = ctrl;
    state.running = true;
    state.progressPct = 0;

    const job = {
      id: `pre-${Date.now()}`,
      kind: "prefill",
      model: state.serverModel,
      startedAt: Date.now(),
      status: "running",
      config: { sizes },
      results: [],
    };
    state.activeJob = job;
    render();

    try {
      const doneStatus = await runServerBench({
        mode: "prefill",
        sizes,
      }, job, ctrl);
      job.status = ctrl.signal.aborted ? "cancelled" : (doneStatus || "completed");
    } catch (e) {
      job.status = ctrl.signal.aborted ? "cancelled" : "failed";
      job.error = String(e?.message || e);
    } finally {
      job.finishedAt = Date.now();
      state.running = false;
      state.abortCtrl = null;
      state.statusText = "";
      state.liveText = "";
      if (job.results.length) {
        state.history = [job, ...state.history.filter(x => x.id !== job.id)].slice(0, MAX_HISTORY);
        saveHistory(state.history);
      }
      render();
    }
  }

  function buildShareText(job) {
    if (!job || !job.results || !job.results.length) return "";
    if (job.kind === "decode") {
      const cfg = job.config || {};
      const ctx = cfg.startCtx ? `, ctx=${fmtSize(cfg.startCtx)}` : "";
      const head = `${job.model} | decode tok/s (${cfg.promptType}, max=${cfg.maxTokens}, T=${cfg.temperature}, think=${cfg.thinking ? "on" : "off"}${ctx}):`;
      const lines = job.results.map(r => {
        if (r.streamsOk > 0) {
          const al = r.al > 0 ? ` · AL ${r.al.toFixed(2)}` : "";
          return `×${r.concurrency}  ${r.aggregateDecodeTps.toFixed(1)} agg  ${r.meanDecodeTps.toFixed(1)}/str  · TTFT ${fmtTtft(r.meanTtftMs)}${al}`;
        }
        return `×${r.concurrency}  failed — ${r.error || "error"}`;
      });
      return [head, "", ...lines].join("\n");
    }
    const head = `${job.model} | prefill tok/s (cold, cache flushed):`;
    const lines = job.results.map(r => {
      const lbl = fmtSize(r.targetTokens);
      if (r.error || !(r.prefillTps > 0)) return `${lbl}  failed — ${r.error || "no rate"}`;
      return `${lbl}  ${r.prefillTps.toFixed(1)} tok/s  · TTFT ${fmtTtft(r.ttftMs)}  · ${r.promptTokens.toLocaleString()} tok`;
    });
    return [head, "", ...lines].join("\n");
  }

  function copyText(txt) {
    if (!txt) return;
    const mark = () => {
      state.copiedUntil = Date.now() + 2000;
      renderResultsOnly();
      setTimeout(() => renderResultsOnly(), 2100);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(mark).catch(() => fallbackCopy(txt, mark));
    } else {
      fallbackCopy(txt, mark);
    }
  }

  function fallbackCopy(txt, done) {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_) {}
    ta.remove();
    done();
  }

  function renderResultsHtml() {
    const job = state.activeJob;
    let statusBar = "";
    if (state.running) {
      statusBar = `<div class="bn-stat run"><span>${esc(state.statusText)}</span><b>${esc(state.liveText)}</b></div>`
        + `<div class="bn-prog"><i style="width:${state.progressPct}%"></i></div>`;
    } else if (job) {
      const stLabel = job.status === "completed" ? t("bench.completed") : job.status === "cancelled" ? t("bench.cancelled") : t("bench.failed");
      const meta = job.kind === "decode"
        ? `${job.config.promptType} · max ${job.config.maxTokens} · T=${job.config.temperature}${job.config.thinking ? " · think" : ""}${job.config.startCtx ? ` · ctx ${fmtSize(job.config.startCtx)}` : ""}`
        : `${(job.config.sizes || []).map(fmtSize).join(" / ")}`;
      const copied = Date.now() < state.copiedUntil;
      statusBar = `<div class="bn-stat"><span>${esc(stLabel)} · ${esc(meta)}</span>`
        + `<button type="button" class="bn-btn" id="bn-copy">${esc(copied ? t("bench.copied") : t("bench.copy"))}</button></div>`
        + (job.status === "failed" && job.error ? `<div class="bn-hint" style="color:var(--err);margin-bottom:8px">${esc(job.error)}</div>` : "");
    }

    if (!job || !job.results || !job.results.length) {
      return statusBar + `<div class="empty">${esc(t("bench.noRuns"))}</div>`;
    }

    if (job.kind === "decode") {
      const maxRate = Math.max(1, ...job.results.map(r => r.aggregateDecodeTps || 0));
      const cards = job.results.map(r => {
        const failed = r.streamsOk === 0;
        const pct = failed ? 0 : Math.max(3, Math.round((r.aggregateDecodeTps / maxRate) * 100));
        const alHtml = r.al > 0 ? `<span>AL <strong>${r.al.toFixed(2)}</strong></span>` : "";
        const ctxHtml = r.contextTokens > 0
          ? `<span>ctx <strong>${fmtSize(r.contextTokens)}</strong>${r.warmed && r.cachedTokens > 0 ? ` · ${esc(t("bench.cached"))}` : ""}</span>`
          : "";
        return `<article class="bn-card${failed ? " fail" : ""}">`
          + `<div class="bn-card-top">`
          + `<div class="bn-load"><span class="bn-badge">×${r.concurrency}</span><div class="bn-facts">`
          + `${ctxHtml}<span>${esc(t("bench.ttft"))} <strong>${fmtTtft(r.meanTtftMs)}</strong></span>`
          + `<span><strong>${r.streamsOk}/${r.streamsOk + r.streamsFailed}</strong> ${esc(t("bench.streams"))}</span>${alHtml}`
          + `</div></div>`
          + `<div class="bn-speeds">`
          + `<div class="bn-met"><span>${esc(t("bench.aggregate"))}</span><b class="hot">${failed ? "-" : r.aggregateDecodeTps.toFixed(1)}<small>tok/s</small></b></div>`
          + `<div class="bn-met"><span>${esc(t("bench.perStream"))}</span><b>${failed ? "-" : r.meanDecodeTps.toFixed(1)}<small>tok/s</small></b></div>`
          + `</div></div>`
          + (failed ? `<div class="bn-hint" style="color:var(--err)">${esc(r.error || "failed")}</div>` : `<div class="bn-bar"><i style="width:${pct}%"></i></div>`)
          + `</article>`;
      }).join("");
      return statusBar + `<div class="bn-list">${cards}</div>`;
    }

    const maxPre = Math.max(1, ...job.results.map(r => r.prefillTps || 0));
    const cards = job.results.map(r => {
      const failed = Boolean(r.error) || !(r.prefillTps > 0);
      const pct = failed ? 0 : Math.max(3, Math.round((r.prefillTps / maxPre) * 100));
      return `<article class="bn-card${failed ? " fail" : ""}">`
        + `<div class="bn-card-top">`
        + `<div class="bn-load"><span class="bn-badge">${esc(fmtSize(r.targetTokens))}</span><div class="bn-facts">`
        + `<span><strong>${r.promptTokens ? r.promptTokens.toLocaleString() : "-"}</strong> tok</span>`
        + `<span>cached <strong>${r.cachedTokens || 0}</strong></span>`
        + `</div></div>`
        + `<div class="bn-speeds">`
        + `<div class="bn-met"><span>${esc(t("bench.prefillRate"))}</span><b class="hot">${failed ? "-" : r.prefillTps.toFixed(1)}<small>tok/s</small></b></div>`
        + `<div class="bn-met"><span>${esc(t("bench.ttft"))}</span><b>${fmtTtft(r.ttftMs)}</b></div>`
        + `</div></div>`
        + (failed ? `<div class="bn-hint" style="color:var(--err)">${esc(r.error || "failed")}</div>` : `<div class="bn-bar"><i style="width:${pct}%"></i></div>`)
        + `</article>`;
    }).join("");
    return statusBar + `<div class="bn-list">${cards}</div>`;
  }

  function renderResultsOnly() {
    if (!state.root) return;
    const box = state.root.querySelector("#bn-res");
    if (!box) return;
    const st = box.scrollTop;
    box.innerHTML = renderResultsHtml();
    box.scrollTop = st;
    const copyBtn = box.querySelector("#bn-copy");
    if (copyBtn) copyBtn.onclick = () => copyText(buildShareText(state.activeJob));
  }

  function renderHistoryHtml() {
    const rows = state.history.map(h => {
      const peak = h.kind === "decode"
        ? Math.max(0, ...(h.results || []).map(r => r.aggregateDecodeTps || 0))
        : Math.max(0, ...(h.results || []).map(r => r.prefillTps || 0));
      const label = h.kind === "decode"
        ? `×${(h.config?.concurrency || []).join(",")}`
        : (h.config?.sizes || []).map(fmtSize).join(",");
      const active = state.activeJob && state.activeJob.id === h.id;
      return `<button type="button" class="bn-hrow" data-hid="${esc(h.id)}" aria-current="${active}">`
        + `<div class="bn-hrow-top"><span>${fmtTime(h.startedAt)} · ${h.kind === "decode" ? "DEC" : "PRE"}</span><b>${peak > 0 ? `${peak.toFixed(1)} tok/s` : "-"}</b></div>`
        + `<div class="bn-hrow-sub">${esc(label)}</div></button>`;
    }).join("");
    return `<h3>${esc(t("bench.history"))} <span>${state.history.length}</span></h3>`
      + (rows || `<div class="qnone">-</div>`)
      + (state.history.length ? `<button type="button" class="bn-btn" id="bn-clear-hist" style="margin-top:6px">${esc(t("bench.clearHistory"))}</button>` : "");
  }

  function render() {
    const root = state.root;
    if (!root) return;
    const dis = state.running ? " disabled" : "";

    let cfgBody = "";
    if (state.mode === "decode") {
      const cChips = CONCURRENCY_OPTIONS.map(c => {
        const on = state.concurrency.includes(c);
        return `<button type="button" class="bn-chip" data-c="${c}" aria-pressed="${on}"${dis}>×${c}</button>`;
      }).join("");
      const ctxChips = START_CTX_PRESETS.filter(n => n === 0 || n <= state.maxContext - 1024).map(n => {
        const on = state.startCtx === n;
        return `<button type="button" class="bn-chip" data-sctx="${n}" aria-pressed="${on}"${dis}>${esc(fmtSize(n))}</button>`;
      }).join("");
      const overSlots = state.concurrency.some(c => c > state.maxSlots);
      cfgBody = `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.concurrency"))}</span><div class="bn-chips">${cChips}</div>`
        + (overSlots ? `<span class="bn-hint">${esc(t("bench.queueNote", { slots: state.maxSlots }))}</span>` : "")
        + `</div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-ptype">${esc(t("bench.promptType"))}</label>`
        + `<select class="bn-sel" id="bn-ptype"${dis}>`
        + `<option value="code"${state.promptType === "code" ? " selected" : ""}>${esc(t("bench.typeCode"))}</option>`
        + `<option value="structured"${state.promptType === "structured" ? " selected" : ""}>${esc(t("bench.typeStructured"))}</option>`
        + `<option value="prose"${state.promptType === "prose" ? " selected" : ""}>${esc(t("bench.typeProse"))}</option>`
        + `<option value="json"${state.promptType === "json" ? " selected" : ""}>${esc(t("bench.typeJson"))}</option>`
        + `</select></div>`
        + `<div class="bn-row2">`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-maxtok">${esc(t("bench.maxTokens"))}</label><input class="bn-in" id="bn-maxtok" type="number" min="32" max="4096" step="32" value="${state.maxTokens}"${dis}></div>`
        + `<div class="bn-grp"><label class="bn-lbl" for="bn-temp">${esc(t("bench.temperature"))}</label><input class="bn-in" id="bn-temp" type="number" min="0" max="2" step="0.1" value="${state.temperature}"${dis}></div>`
        + `</div>`
        + `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.startCtx"))}</span><div class="bn-chips">${ctxChips}</div></div>`
        + `<div class="bn-row2">`
        + `<label class="bn-check"><input type="checkbox" id="bn-think"${state.thinking ? " checked" : ""}${dis}><span>${esc(t("bench.thinking"))}</span></label>`
        + `<label class="bn-check"><input type="checkbox" id="bn-flush"${state.flushCache ? " checked" : ""}${dis}><span>${esc(t("bench.flushCache"))}</span></label>`
        + `</div>`;
    } else {
      const sChips = state.prefillOptions.map(sz => {
        const fits = sz <= state.maxContext;
        const on = fits && state.prefillSizes.includes(sz);
        return `<button type="button" class="bn-chip" data-psz="${sz}" aria-pressed="${on}"${!fits || state.running ? " disabled" : ""}>${esc(fmtSize(sz))}</button>`;
      }).join("");
      cfgBody = `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.contextSizes"))}</span><div class="bn-chips">${sChips}</div></div>`
        + `<div class="bn-grp"><span class="bn-lbl">${esc(t("bench.customSize"))}</span>`
        + `<div class="bn-custom"><input class="bn-in" id="bn-custom-sz" type="text" placeholder="e.g. 96k, 200k"${dis}>`
        + `<button type="button" class="bn-btn" id="bn-add-sz"${dis}>${esc(t("bench.add"))}</button></div></div>`;
    }

    const canRun = state.mode === "decode" ? state.concurrency.length > 0 : state.prefillSizes.length > 0;
    const actionBtn = state.running
      ? `<button type="button" class="bn-btn danger" id="bn-cancel">${esc(t("bench.cancel"))}</button>`
      : `<button type="button" class="bn-btn primary" id="bn-run"${canRun ? "" : " disabled"}>${esc(t("bench.run"))}</button>`;

    root.innerHTML = `<div class="bn">`
      + `<div class="bn-cfg">`
      + `<div class="bn-mode" role="group">`
      + `<button type="button" data-mode="decode" aria-pressed="${state.mode === "decode"}"${dis}>${esc(t("bench.decode"))}</button>`
      + `<button type="button" data-mode="prefill" aria-pressed="${state.mode === "prefill"}"${dis}>${esc(t("bench.prefill"))}</button>`
      + `</div>`
      + cfgBody
      + `<div class="bn-acts">${actionBtn}</div>`
      + `</div>`
      + `<div class="bn-res" id="bn-res">${renderResultsHtml()}</div>`
      + `<aside class="bn-hist" id="bn-hist">${renderHistoryHtml()}</aside>`
      + `</div>`;

    // Wire events cleanly
    root.querySelectorAll("[data-mode]").forEach(b => {
      b.onclick = () => { if (!state.running) { state.mode = b.dataset.mode; render(); } };
    });
    root.querySelectorAll("[data-c]").forEach(b => {
      b.onclick = () => {
        const c = Number(b.dataset.c);
        state.concurrency = state.concurrency.includes(c)
          ? state.concurrency.filter(x => x !== c)
          : [...state.concurrency, c].sort((a, b) => a - b);
        render();
      };
    });
    root.querySelectorAll("[data-sctx]").forEach(b => {
      b.onclick = () => { state.startCtx = Number(b.dataset.sctx); render(); };
    });
    root.querySelectorAll("[data-psz]").forEach(b => {
      b.onclick = () => {
        const sz = Number(b.dataset.psz);
        state.prefillSizes = state.prefillSizes.includes(sz)
          ? state.prefillSizes.filter(x => x !== sz)
          : [...state.prefillSizes, sz].sort((a, b) => a - b);
        render();
      };
    });
    const pt = root.querySelector("#bn-ptype");
    if (pt) pt.onchange = () => { state.promptType = pt.value; };
    const mt = root.querySelector("#bn-maxtok");
    if (mt) mt.onchange = () => { state.maxTokens = Math.max(32, Math.min(4096, Math.round(Number(mt.value) || 256))); mt.value = state.maxTokens; };
    const tp = root.querySelector("#bn-temp");
    if (tp) tp.onchange = () => { state.temperature = Math.max(0, Math.min(2, Number(tp.value) || 0)); tp.value = state.temperature; };
    const th = root.querySelector("#bn-think");
    if (th) th.onchange = () => { state.thinking = th.checked; };
    const fl = root.querySelector("#bn-flush");
    if (fl) fl.onchange = () => { state.flushCache = fl.checked; };

    const addCustom = () => {
      const inp = root.querySelector("#bn-custom-sz");
      if (!inp) return;
      const n = parseSize(inp.value, state.maxContext);
      if (!n) return;
      if (!state.prefillOptions.includes(n)) state.prefillOptions = [...state.prefillOptions, n].sort((a, b) => a - b);
      if (!state.prefillSizes.includes(n)) state.prefillSizes = [...state.prefillSizes, n].sort((a, b) => a - b);
      render();
    };
    const addBtn = root.querySelector("#bn-add-sz");
    if (addBtn) addBtn.onclick = addCustom;
    const custInp = root.querySelector("#bn-custom-sz");
    if (custInp) custInp.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); addCustom(); } };

    const runBtn = root.querySelector("#bn-run");
    if (runBtn) runBtn.onclick = () => (state.mode === "decode" ? startDecodeRun() : startPrefillRun());
    const cancelBtn = root.querySelector("#bn-cancel");
    if (cancelBtn) cancelBtn.onclick = () => state.abortCtrl?.abort();
    const copyBtn = root.querySelector("#bn-copy");
    if (copyBtn) copyBtn.onclick = () => copyText(buildShareText(state.activeJob));
    const clearBtn = root.querySelector("#bn-clear-hist");
    if (clearBtn) clearBtn.onclick = () => {
      state.history = [];
      saveHistory([]);
      if (!state.running) state.activeJob = null;
      render();
    };
    root.querySelectorAll("[data-hid]").forEach(b => {
      b.onclick = () => {
        if (state.running) return;
        const found = state.history.find(x => x.id === b.dataset.hid);
        if (found) { state.activeJob = found; render(); }
      };
    });
  }

  window.PICO_BENCH = {
    isRunning: () => state.running,
    sync: snapshot => {
      if (!snapshot) return;
      const eng = snapshot.engine || {};
      if (eng.model) state.serverModel = eng.model;
      if (eng.max_slots) state.maxSlots = eng.max_slots;
      if (eng.max_context) state.maxContext = eng.max_context;
    },
    mount: (el, snapshot) => {
      window.PICO_BENCH.sync(snapshot);
      state.root = el;
      if (!state.mounted) {
        state.mounted = true;
        render();
      }
    },
  };
})();
