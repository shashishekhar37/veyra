# ruff: noqa: E501
"""Zero-dependency interactive local playground UI served at GET /."""

from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Veyra — Live Recommendation Engine Playground</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131b31;
      --panel-alt: #1a2442;
      --border: #263357;
      --text: #e6ecff;
      --muted: #93a4cc;
      --accent: #6366f1;
      --accent-hover: #818cf8;
      --green: #10b981;
      --amber: #f59e0b;
      --pink: #ec4899;
      --radius: 12px;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      background: radial-gradient(circle at top right, #172144 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.45;
    }
    .container { max-width: 1240px; margin: 0 auto; padding: 24px 20px 60px; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; margin-bottom: 22px; padding-bottom: 18px; border-bottom: 1px solid var(--border);
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .logo {
      width: 40px; height: 40px; border-radius: 10px;
      background: linear-gradient(135deg, #6366f1, #06b6d4);
      display: grid; place-items: center; font-weight: 800; font-size: 20px; color: white;
      box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35);
    }
    h1 { font-size: 22px; letter-spacing: -0.02em; }
    .subtitle { font-size: 13px; color: var(--muted); }
    .header-links { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px;
      border-radius: 999px; font-size: 12px; font-weight: 600;
      background: var(--panel); border: 1px solid var(--border); color: var(--text);
      text-decoration: none;
    }
    .pill:hover { border-color: var(--accent); }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); }
    .dot.warn { background: var(--amber); }

    .controls {
      background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
      padding: 18px; margin-bottom: 18px; display: grid;
      grid-template-columns: 1.1fr 1.3fr 0.55fr 0.85fr 0.85fr auto; gap: 14px; align-items: end;
    }
    @media (max-width: 980px) { .controls { grid-template-columns: 1fr 1fr; } }
    label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 6px; }
    input[type="text"], input[type="number"], select {
      width: 100%; padding: 9px 12px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--bg); color: var(--text); font-size: 14px; outline: none;
    }
    input[type="text"]:focus, input[type="number"]:focus, select:focus { border-color: var(--accent); }
    input[type="range"] { width: 100%; accent-color: var(--accent); }
    .range-val { float: right; color: var(--text); font-family: ui-monospace, monospace; }
    .btn {
      padding: 10px 18px; border-radius: 8px; border: none; font-weight: 600; font-size: 14px;
      cursor: pointer; background: var(--accent); color: white; transition: background 0.15s;
      white-space: nowrap;
    }
    .btn:hover { background: var(--accent-hover); }
    .btn:disabled { opacity: 0.55; cursor: wait; }
    .presets {
      grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
      padding-top: 8px; border-top: 1px solid rgba(255,255,255,0.06); font-size: 12px; color: var(--muted);
    }
    .preset-btn {
      padding: 5px 10px; border-radius: 6px; border: 1px solid var(--border);
      background: var(--panel-alt); color: var(--text); font-size: 12px; cursor: pointer;
    }
    .preset-btn:hover { border-color: var(--accent); color: white; }

    .stats-grid {
      display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 18px;
    }
    @media (max-width: 900px) { .stats-grid { grid-template-columns: repeat(2, 1fr); } }
    .stat-card {
      background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
      padding: 14px 16px;
    }
    .stat-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
    .stat-value { font-size: 22px; font-weight: 700; margin-top: 4px; font-family: ui-monospace, monospace; }
    .stat-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

    .stages {
      display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px;
      background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
      padding: 10px 14px; align-items: center; font-size: 12px;
    }
    .stage-chip {
      padding: 4px 9px; border-radius: 6px; background: var(--panel-alt);
      font-family: ui-monospace, monospace; font-size: 12px; color: #cbd5e1;
    }
    .stage-chip strong { color: #38bdf8; }

    .main-grid { display: grid; grid-template-columns: 2.3fr 1fr; gap: 18px; align-items: start; }
    @media (max-width: 980px) { .main-grid { grid-template-columns: 1fr; } }

    .cards-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px;
    }
    .item-card {
      background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
      padding: 14px; display: flex; flex-direction: column; justify-content: space-between;
      gap: 10px; transition: transform 0.12s, border-color 0.15s;
    }
    .item-card:hover { transform: translateY(-2px); border-color: var(--accent); }
    .item-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .rank-badge {
      font-family: ui-monospace, monospace; font-weight: 700; font-size: 12px;
      color: #a5b4fc; background: rgba(99, 102, 241, 0.16); padding: 2px 8px; border-radius: 6px;
    }
    .badges { display: flex; gap: 5px; flex-wrap: wrap; }
    .badge {
      font-size: 10px; font-weight: 700; text-transform: uppercase; padding: 2px 7px;
      border-radius: 999px; letter-spacing: 0.03em;
    }
    .badge.cat { background: rgba(56, 189, 248, 0.14); color: #7dd3fc; }
    .badge.cold { background: rgba(236, 72, 153, 0.18); color: #f472b6; }
    .badge.explore { background: rgba(245, 158, 11, 0.18); color: #fbbf24; }
    .badge.fallback { background: rgba(239, 68, 68, 0.18); color: #f87171; }
    .item-title { font-size: 15px; font-weight: 600; color: var(--text); }
    .item-meta { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
    .item-actions { display: flex; gap: 8px; margin-top: 4px; }
    .act-btn {
      flex: 1; padding: 7px 10px; border-radius: 7px; font-size: 12px; font-weight: 600;
      cursor: pointer; border: 1px solid var(--border); background: var(--panel-alt); color: var(--text);
    }
    .act-btn:hover { border-color: var(--accent); background: rgba(99, 102, 241, 0.22); }
    .act-btn.buy { border-color: rgba(16, 185, 129, 0.45); color: #6ee7b7; }
    .act-btn.buy:hover { background: rgba(16, 185, 129, 0.2); }

    .sidebar {
      background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
      padding: 16px; position: sticky; top: 18px;
    }
    .sidebar h2 { font-size: 15px; margin-bottom: 6px; }
    .sidebar p { font-size: 12px; color: var(--muted); margin-bottom: 12px; }
    .log-list { display: flex; flex-direction: column; gap: 8px; max-height: 460px; overflow-y: auto; }
    .log-entry {
      background: var(--bg); border: 1px solid var(--border); border-radius: 8px;
      padding: 9px 10px; font-size: 12px; font-family: ui-monospace, monospace;
    }
    .log-entry .ok { color: var(--green); font-weight: 700; }
    .log-entry .err { color: var(--amber); font-weight: 700; }
    .log-entry .dim { color: var(--muted); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <div class="logo">V</div>
        <div>
          <h1>Veyra Recommendation Engine</h1>
          <div class="subtitle">ContentVAE + Two-Tower + LightGBM ONNX &middot; Qdrant ANN &middot; Closed-Loop Redis Stream</div>
        </div>
      </div>
      <div class="header-links">
        <span class="pill" id="health-pill"><span class="dot"></span> Loading health...</span>
        <a class="pill" href="/docs" target="_blank">Swagger API Docs</a>
        <a class="pill" href="/metrics" target="_blank">Raw /metrics</a>
      </div>
    </header>

    <section class="controls">
      <div>
        <label for="dataset-select">Active Dataset</label>
        <select id="dataset-select">
          <option value="">Loading datasets...</option>
        </select>
      </div>
      <div>
        <label for="entity-id">Entity / Customer ID</label>
        <input id="entity-id" type="text" value="user_1" placeholder="e.g. user_1, amz_..., cust_00001" />
      </div>
      <div>
        <label for="top-k">Top-K</label>
        <input id="top-k" type="number" min="1" max="50" value="12" />
      </div>
      <div>
        <label for="diversity">MMR Relevance &lambda; <span class="range-val" id="div-val">0.70</span></label>
        <input id="diversity" type="range" min="0" max="1" step="0.05" value="0.70" />
      </div>
      <div>
        <label for="explore">Exploration &epsilon; <span class="range-val" id="eps-val">0.05</span></label>
        <input id="explore" type="range" min="0" max="0.5" step="0.05" value="0.05" />
      </div>
      <button class="btn" id="fetch-btn">Recommend</button>

      <div class="presets" id="presets-bar">
        <span>Quick profiles:</span>
      </div>
    </section>

    <section class="stats-grid">
      <div class="stat-card">
        <div class="stat-label">Request Latency</div>
        <div class="stat-value" id="stat-latency">-- ms</div>
        <div class="stat-sub" id="stat-fallback">Target &lt; 30ms P99</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Service P50 / P99</div>
        <div class="stat-value" id="stat-p99">-- / --</div>
        <div class="stat-sub">Live rolling ms</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Catalog Indexed</div>
        <div class="stat-value" id="stat-items">--</div>
        <div class="stat-sub" id="stat-dataset-sub">Qdrant HNSW vectors</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Unique Categories</div>
        <div class="stat-value" id="stat-cats">--</div>
        <div class="stat-sub">MMR diversity spread</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Stream Processed</div>
        <div class="stat-value" id="stat-worker">0</div>
        <div class="stat-sub">veyra:events worker</div>
      </div>
    </section>

    <section class="stages" id="stages-bar">
      <span style="color:var(--muted);font-weight:600;">Stage Timings:</span>
      <span class="stage-chip">Waiting for first request...</span>
    </section>

    <div class="main-grid">
      <main>
        <div class="cards-grid" id="cards-grid"></div>
      </main>
      <aside class="sidebar">
        <h2>Closed-Loop Feedback Stream</h2>
        <p>Click <strong>Click</strong> or <strong>Purchase</strong> on any card to send <code>POST /feedback</code> &rarr; Redis Stream <code>veyra:events</code> &rarr; live session update &amp; automatic deduplication.</p>
        <div class="log-list" id="event-log">
          <div class="log-entry dim">No live feedback sent yet. Click an item card to watch real-time re-personalization!</div>
        </div>
      </aside>
    </div>
  </div>

  <script>
    const datasetSelect = document.getElementById("dataset-select");
    const entityInput = document.getElementById("entity-id");
    const topKInput = document.getElementById("top-k");
    const divInput = document.getElementById("diversity");
    const epsInput = document.getElementById("explore");
    const divVal = document.getElementById("div-val");
    const epsVal = document.getElementById("eps-val");
    const fetchBtn = document.getElementById("fetch-btn");
    const presetsBar = document.getElementById("presets-bar");
    const cardsGrid = document.getElementById("cards-grid");
    const eventLog = document.getElementById("event-log");

    let datasetsMeta = [];

    divInput.addEventListener("input", () => { divVal.textContent = Number(divInput.value).toFixed(2); });
    epsInput.addEventListener("input", () => { epsVal.textContent = Number(epsInput.value).toFixed(2); });

    fetchBtn.addEventListener("click", fetchRecommendations);
    entityInput.addEventListener("keydown", (e) => { if (e.key === "Enter") fetchRecommendations(); });

    datasetSelect.addEventListener("change", async () => {
      const target = datasetSelect.value;
      if (!target) return;
      fetchBtn.disabled = true;
      datasetSelect.disabled = true;
      document.getElementById("stat-fallback").textContent = `Loading ${target}...`;
      try {
        const res = await fetch("/datasets/switch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset: target }),
        });
        const dsData = await res.json();
        if (!res.ok) {
          const detail = String(dsData.detail || res.statusText)
            .replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
          appendLog(`<span class="err">SWITCH FAILED</span> ${detail}`);
          document.getElementById("stat-fallback").textContent = "Switch failed";
          const listRes = await fetch("/datasets");
          if (listRes.ok) renderDatasets(await listRes.json(), false);
          return;
        }
        renderDatasets(dsData, true);
        appendLog(`<span class="ok">SWITCHED</span> dataset &rarr; <strong>${dsData.active_dataset}</strong>`);
        await fetchRecommendations();
      } finally {
        fetchBtn.disabled = false;
        datasetSelect.disabled = false;
      }
    });

    function renderDatasets(dsData, resetEntity) {
      datasetsMeta = dsData.datasets || [];
      datasetSelect.innerHTML = "";
      datasetsMeta.forEach((ds) => {
        const opt = document.createElement("option");
        opt.value = ds.name;
        opt.textContent = `${ds.name} (${ds.num_items.toLocaleString()} items)`;
        if (ds.name === dsData.active_dataset) opt.selected = true;
        datasetSelect.appendChild(opt);
      });

      const active = datasetsMeta.find((d) => d.name === dsData.active_dataset) || datasetsMeta[0];
      document.getElementById("stat-dataset-sub").textContent = active
        ? `Dataset: ${active.name}`
        : "Qdrant HNSW vectors";

      presetsBar.innerHTML = "<span>Quick profiles:</span>";
      const samples = (active && active.sample_entities && active.sample_entities.length)
        ? active.sample_entities
        : ["user_1"];

      samples.forEach((eid, idx) => {
        const btn = document.createElement("button");
        btn.className = "preset-btn";
        btn.textContent = `Warm #${idx + 1} (${eid.length > 18 ? eid.slice(0, 18) + "..." : eid})`;
        btn.addEventListener("click", () => {
          entityInput.value = eid;
          fetchRecommendations();
        });
        presetsBar.appendChild(btn);
      });

      const coldBtn = document.createElement("button");
      coldBtn.className = "preset-btn";
      coldBtn.textContent = "Brand-New Cold User (new_visitor_live)";
      coldBtn.addEventListener("click", () => {
        entityInput.value = "new_visitor_live";
        fetchRecommendations();
      });
      presetsBar.appendChild(coldBtn);

      if (resetEntity && samples.length > 0) {
        entityInput.value = samples[0];
      }
    }

    async function refreshHealthAndMetrics() {
      const [hRes, mRes] = await Promise.all([fetch("/health"), fetch("/metrics")]);
      const h = await hRes.json();
      const m = await mRes.json();
      const pill = document.getElementById("health-pill");
      pill.innerHTML = `<span class="dot ${h.status === "ok" ? "" : "warn"}"></span> ${h.status.toUpperCase()} &middot; ONNX + Worker ${h.stream_worker_running ? "ON" : "OFF"}`;
      document.getElementById("stat-items").textContent = h.num_items.toLocaleString();
      document.getElementById("stat-p99").textContent = `${m.p50_latency_ms.toFixed(1)} / ${m.p99_latency_ms.toFixed(1)}`;
      document.getElementById("stat-worker").textContent = m.worker_events_processed;
    }

    function appendLog(html) {
      if (eventLog.children.length === 1 && eventLog.children[0].classList.contains("dim")) {
        eventLog.innerHTML = "";
      }
      const div = document.createElement("div");
      div.className = "log-entry";
      div.innerHTML = html;
      eventLog.prepend(div);
    }

    async function sendFeedback(itemId, title, eventType, eventValue) {
      const entityId = entityInput.value.trim() || "new_visitor_live";
      const res = await fetch("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entity_id: entityId,
          item_id: itemId,
          event_type: eventType,
          event_value: eventValue,
          session_id: "live_ui_session",
        }),
      });
      const data = await res.json();
      appendLog(
        `<span class="ok">${eventType.toUpperCase()}</span> <strong>${itemId}</strong> (${title})<br/>` +
        `<span class="dim">entity=${entityId} &middot; stream=${data.stream_id}</span>`
      );
      await new Promise((r) => setTimeout(r, 120));
      await fetchRecommendations();
    }

    async function fetchRecommendations() {
      const entityId = encodeURIComponent(entityInput.value.trim() || "new_visitor_live");
      const k = topKInput.value || 12;
      const div = divInput.value;
      const eps = epsInput.value;
      const res = await fetch(`/recommend/${entityId}?k=${k}&diversity=${div}&explore_eps=${eps}`);
      const data = await res.json();

      document.getElementById("stat-latency").textContent = `${data.latency_ms.toFixed(2)} ms`;
      document.getElementById("stat-fallback").textContent = data.fallback_used
        ? `Fallback: ${data.fallback_reason}`
        : "ONNX + Qdrant Live";

      const uniqueCats = new Set(data.items.map((it) => it.category)).size;
      document.getElementById("stat-cats").textContent = `${uniqueCats} / ${data.items.length}`;

      const t = data.timings;
      document.getElementById("stages-bar").innerHTML = `
        <span style="color:var(--muted);font-weight:600;">Stage Timings:</span>
        <span class="stage-chip">Session <strong>${t.session_ms.toFixed(2)}ms</strong></span>
        <span class="stage-chip">ONNX User <strong>${t.encode_ms.toFixed(2)}ms</strong></span>
        <span class="stage-chip">Qdrant ANN <strong>${t.ann_ms.toFixed(2)}ms</strong></span>
        <span class="stage-chip">Enrich <strong>${t.enrich_ms.toFixed(2)}ms</strong></span>
        <span class="stage-chip">LGBM ONNX <strong>${t.rank_ms.toFixed(2)}ms</strong></span>
        <span class="stage-chip">MMR Rerank <strong>${t.rerank_ms.toFixed(2)}ms</strong></span>
      `;

      cardsGrid.innerHTML = "";
      data.items.forEach((item) => {
        const card = document.createElement("div");
        card.className = "item-card";
        const sourceBadge = item.source === "exploration"
          ? `<span class="badge explore">explore</span>`
          : item.source === "trending_fallback"
          ? `<span class="badge fallback">fallback</span>`
          : "";
        const coldBadge = item.is_cold_item ? `<span class="badge cold">cold SKU</span>` : "";

        card.innerHTML = `
          <div>
            <div class="item-top">
              <span class="rank-badge">#${item.rank}</span>
              <div class="badges">
                <span class="badge cat">${item.category}</span>
                ${coldBadge}${sourceBadge}
              </div>
            </div>
            <div class="item-title" style="margin-top:8px;">${item.title}</div>
            <div class="item-meta" style="margin-top:4px;">${item.item_id} &middot; score ${item.score.toFixed(4)}</div>
          </div>
          <div class="item-actions">
            <button class="act-btn click-btn">Click (+2)</button>
            <button class="act-btn buy buy-btn">Purchase (+5)</button>
          </div>
        `;
        card.querySelector(".click-btn").addEventListener("click", () =>
          sendFeedback(item.item_id, item.title, "click", 2.0)
        );
        card.querySelector(".buy-btn").addEventListener("click", () =>
          sendFeedback(item.item_id, item.title, "purchase", 5.0)
        );
        cardsGrid.appendChild(card);
      });

      await refreshHealthAndMetrics();
    }

    async function init() {
      const dsRes = await fetch("/datasets");
      const dsData = await dsRes.json();
      renderDatasets(dsData, true);
      await fetchRecommendations();
    }

    init();
  </script>
</body>
</html>
"""
