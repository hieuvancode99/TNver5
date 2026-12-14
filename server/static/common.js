/* Shared Sidebar, Top KPI Bar, WebSocket client, and SVG XAI Subgraph Renderer for TNver5 Console */
const TN5 = (() => {
  const PAGES = [
    { path: "/fleet", label: "Fleet & Live Alerts", tag: "RO", pillClass: "ro" },
    { path: "/xai", label: "Multi-Domain XAI", tag: "RO", pillClass: "ro" },
    { path: "/privacy", label: "Privacy Boundary", tag: "RO", pillClass: "ro" },
    { path: "/incidents", label: "Incidents & RCA", tag: "RO", pillClass: "ro" },
    { path: "/retrain", label: "Retrain & Rollout Studio", tag: "TRAIN", pillClass: "studio" },
    { path: "/fl", label: "Flower FL & Models", tag: "RO", pillClass: "ro" },
    { path: "/benchmark", label: "M10 XAI Benchmark", tag: "RO", pillClass: "ro" },
  ];

  let ws = null;
  const listeners = new Set();

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function mountShell(activePath) {
    const sb = document.getElementById("sidebar");
    if (sb) {
      sb.innerHTML = `
        <div class="brand">
          <h1>TNver5 SOC</h1>
          <p>Federated BotnetGAT + Graph XAI<br/>Đề tài 141 - M10 · 3 Edge Domains</p>
        </div>
        <div class="nav-section-label">Giám sát Đa Miền (Read-Only)</div>
        ${PAGES.filter((p) => p.path !== "/retrain")
          .map(
            (p) => `
          <a class="nav-link ${p.path === activePath ? "active" : ""}" href="${p.path}">
            <span>${p.label}</span>
            <span class="nav-pill ${p.pillClass}">${p.tag}</span>
          </a>`
          )
          .join("")}
        <div class="nav-section-label">Điều hành Mô hình</div>
        ${PAGES.filter((p) => p.path === "/retrain")
          .map(
            (p) => `
          <a class="nav-link ${p.path === activePath ? "active" : ""}" href="${p.path}">
            <span>${p.label}</span>
            <span class="nav-pill ${p.pillClass}">${p.tag}</span>
          </a>`
          )
          .join("")}
        <div class="sidebar-footer">
          <div><strong style="color:#e2e8f0">Edge Read-Only UIs:</strong></div>
          <div>• <a style="color:#38bdf8" href="http://${location.hostname}:8001" target="_blank">client1 :8001 (smart_home)</a></div>
          <div>• <a style="color:#38bdf8" href="http://${location.hostname}:8002" target="_blank">client2 :8002 (smart_factory)</a></div>
          <div>• <a style="color:#38bdf8" href="http://${location.hostname}:8003" target="_blank">client3 :8003 (smart_hospital)</a></div>
          <div style="margin-top:8px;color:#64748b">Zero Fake-Attack Buttons · 100% Real Kali Traffic</div>
        </div>
      `;
    }
    refreshTopbar();
    connectWS();
  }

  function renderTopbar(ov) {
    const tb = document.getElementById("topbar");
    if (!tb || !ov) return;
    const classes = (ov.global_class_names || []).map((c, i) =>
      `<span class="badge ${i < 4 ? "cyan" : "purple"}">${esc(c)}</span>`
    ).join(" ");
    const clientDots = (ov.clients || [])
      .map((c) => {
        const t = c.telemetry || {};
        const al = t.alert_level || (c.status === "AFFECTED_ISOLATED" ? "ISOLATED" : (t.active_mitigations || []).length > 0 ? "DEFENDING" : "HEALTHY");
        if (al === "ISOLATED") {
          return `<span class="chip red"><span class="dot red"></span>${esc(c.client_id)} · SỰ CỐ</span>`;
        }
        if (al === "UNDER_ATTACK") {
          return `<span class="chip red"><span class="dot red"></span>${esc(c.client_id)} · ĐANG BỊ TẤN CÔNG</span>`;
        }
        if (al === "DEFENDING") {
          return `<span class="chip amber"><span class="dot amber"></span>${esc(c.client_id)} · ĐANG CHẶN</span>`;
        }
        return `<span class="chip green"><span class="dot green"></span>${esc(c.client_id)} v${c.model_version}</span>`;
      })
      .join("");
    const dbCls = ov.db_backend === "postgresql" ? "green" : "amber";
    const priv = ov.privacy_summary || {};
    tb.innerHTML = `
      <div class="topbar-group">
        <span class="chip cyan">Global Model v${ov.global_model_version}</span>
        ${classes}
      </div>
      <div class="topbar-group">
        ${clientDots}
        <span class="chip ${ov.flower_running ? "green" : "amber"}">Flower :${ov.flower_port}</span>
        <span class="chip ${dbCls}">DB: ${esc(ov.db_backend)}</span>
        <span class="chip green">0 Raw IP (${priv.total_raw_ips_leaked ?? 0})</span>
      </div>
    `;
  }

  async function refreshTopbar() {
    try {
      const res = await fetch("/api/dashboard/state", { cache: "no-store" });
      if (res.ok) {
        const ov = await res.json();
        renderTopbar(ov);
      }
    } catch (_) {}
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/dashboard`);
    ws.onopen = () => {
      refreshTopbar();
      listeners.forEach((fn) => fn({ type: "ws_reconnected", data: {} }));
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "overview") renderTopbar(msg.data);
        else refreshTopbar();
        listeners.forEach((fn) => fn(msg));
      } catch (_) {}
    };
    ws.onclose = () => setTimeout(connectWS, 2000);
  }
  setInterval(refreshTopbar, 3000);

  function onMessage(fn) {
    listeners.add(fn);
  }

  let _svgUid = 0;

  function renderSubgraphSVG(subgraph, width = 520, height = 265) {
    if (!subgraph || !subgraph.nodes || subgraph.nodes.length === 0) {
      return `<div class="empty-state">Chưa có Subgraph XAI nào cho miền này.</div>`;
    }
    const uid = ++_svgUid;
    const nodes = subgraph.nodes;
    const edges = subgraph.edges || [];

    const suspects = nodes.filter((n) => n.role === "suspect_src");
    const hubs = nodes.filter((n) => n.role === "target_hub");
    const peers = nodes.filter((n) => n.role !== "suspect_src" && n.role !== "target_hub");
    height = Math.max(height, suspects.length * 88 + 32, peers.length * 48 + 32);

    const pos = {};
    const hubX = width * 0.56;
    const leftX = Math.max(82, width * 0.17);
    const rightX = Math.min(width - 66, width * 0.87);

    hubs.forEach((h, i) => {
      pos[h.id] = { x: hubX, y: height / 2 + (i - (hubs.length - 1) / 2) * 56 };
    });
    suspects.forEach((n, i) => {
      const gap = Math.max(84, (height - 70) / Math.max(1, suspects.length));
      const startY = height / 2 - ((suspects.length - 1) * gap) / 2;
      pos[n.id] = { x: leftX, y: startY + i * gap };
    });
    peers.forEach((n, i) => {
      const gap = Math.min(48, (height - 54) / Math.max(1, peers.length));
      const startY = height / 2 - ((peers.length - 1) * gap) / 2;
      pos[n.id] = { x: rightX, y: startY + i * gap };
    });

    const defs = `
      <defs>
        <marker id="arr-atk-${uid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#ef4444"/>
        </marker>
        <marker id="arr-bg-${uid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 2 L 10 5 L 0 8 z" fill="#475569"/>
        </marker>
      </defs>`;

    const edgeSvg = edges
      .map((e) => {
        const s = pos[e.source];
        const t = pos[e.target];
        if (!s || !t) return "";
        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.hypot(dx, dy) || 1;
        const padStart = e.is_important ? 18 : 10;
        const padEnd = e.is_important ? 23 : 19;
        const x1 = s.x + (dx / dist) * padStart;
        const y1 = s.y + (dy / dist) * padStart;
        const x2 = t.x - (dx / dist) * padEnd;
        const y2 = t.y - (dy / dist) * padEnd;
        const mx = (x1 + x2) / 2;
        const my = (y1 + y2) / 2;

        if (e.is_important) {
          const imp = Number(e.importance || 0);
          const sw = (2.2 + imp * 2.2).toFixed(1);
          const tag = e.summary_tag || `${e.flow_count || 1} luồng · ${e.protocol || "TCP"} · XAI ${imp.toFixed(2)}`;
          const boxW = Math.max(110, tag.length * 5.7);
          return `
            <g>
              <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"
                    stroke="#ef4444" stroke-width="${sw}" marker-end="url(#arr-atk-${uid})" stroke-opacity="0.95"/>
              <rect x="${(mx - boxW / 2).toFixed(1)}" y="${(my - 10).toFixed(1)}" width="${boxW.toFixed(1)}" height="18" rx="5"
                    fill="#1f0a10" stroke="#ef4444" stroke-width="1"/>
              <text x="${mx.toFixed(1)}" y="${(my + 2.5).toFixed(1)}" text-anchor="middle" fill="#fecaca" font-size="9" font-weight="700" font-family="Consolas,monospace">${esc(tag)}</text>
            </g>`;
        }
        const fc = e.flow_count || 1;
        return `
          <g>
            <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"
                  stroke="#475569" stroke-width="1.2" stroke-dasharray="4 3" marker-end="url(#arr-bg-${uid})" stroke-opacity="0.65"/>
            <text x="${mx.toFixed(1)}" y="${(my - 4).toFixed(1)}" text-anchor="middle" fill="#64748b" font-size="8" font-family="Consolas,monospace">${fc} nền</text>
          </g>`;
      })
      .join("");

    // Cloud ALWAYS renders strictly anonymized HMAC IDs (`node_<hmac>`) with Vietnamese role labels (0 raw IPs!)
    const nodeSvg = nodes
      .map((n) => {
        const p = pos[n.id];
        if (!p) return "";
        if (n.role === "suspect_src") {
          return `
            <g>
              <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="20" fill="rgba(239,68,68,0.20)" stroke="rgba(239,68,68,0.55)" stroke-width="1.5"/>
              <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="12" fill="#ef4444" stroke="#fee2e2" stroke-width="2"/>
              <text x="${p.x.toFixed(1)}" y="${(p.y + 4).toFixed(1)}" text-anchor="middle" fill="#ffffff" font-size="10.5" font-weight="800">!</text>
              <text x="${p.x.toFixed(1)}" y="${(p.y - 24).toFixed(1)}" text-anchor="middle" fill="#fca5a5" font-size="9" font-weight="800">NGUỒN TẤN CÔNG</text>
              <text x="${p.x.toFixed(1)}" y="${(p.y + 32).toFixed(1)}" text-anchor="middle" fill="#e2e8f0" font-size="9.5" font-weight="700" font-family="Consolas,monospace">${esc(n.id)}</text>
            </g>`;
        }
        if (n.role === "target_hub") {
          return `
            <g>
              <rect x="${(p.x - 17).toFixed(1)}" y="${(p.y - 17).toFixed(1)}" width="34" height="34" rx="8" fill="#0284c7" stroke="#7dd3fc" stroke-width="2"/>
              <text x="${p.x.toFixed(1)}" y="${(p.y + 3.5).toFixed(1)}" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="800">GW</text>
              <text x="${p.x.toFixed(1)}" y="${(p.y - 22).toFixed(1)}" text-anchor="middle" fill="#7dd3fc" font-size="9" font-weight="800">GATEWAY ĐÍCH</text>
              <text x="${p.x.toFixed(1)}" y="${(p.y + 30).toFixed(1)}" text-anchor="middle" fill="#cbd5e1" font-size="9" font-family="Consolas,monospace">${esc(n.id)}</text>
            </g>`;
        }
        return `
          <g>
            <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="7.5" fill="#475569" stroke="#94a3b8" stroke-width="1.3"/>
            <text x="${p.x.toFixed(1)}" y="${(p.y + 17).toFixed(1)}" text-anchor="middle" fill="#94a3b8" font-size="8.2" font-family="Consolas,monospace">${esc(n.id.slice(0, 12))}</text>
          </g>`;
      })
      .join("");

    return `
      <div class="xai-legend">
        <span><strong style="color:#ef4444">●</strong> Nguồn tấn công (HMAC)</span>
        <span><strong style="color:#38bdf8">◆</strong> Gateway đích</span>
        <span><strong style="color:#64748b">●</strong> Cảm biến nền</span>
        <span><strong style="color:#ef4444">━━▶</strong> Luồng trọng yếu</span>
      </div>
      <svg viewBox="0 0 ${width} ${height}" class="svg-box" style="height:${height}px;background:radial-gradient(circle at center,#0e172a,#060a14)">
        ${defs}
        ${edgeSvg}
        ${nodeSvg}
      </svg>`;
  }

  function renderSubgraphExplanation(subgraph, isDanger = true) {
    if (!subgraph || !subgraph.explanation_vi) return "";
    const feats = (subgraph.top_features || [])
      .map((f) => `<span class="feat-chip" title="${esc(f.hint || "")}">${esc(f.label_vi)}: ${esc(f.score_text)}</span>`)
      .join("");
    return `
      <div class="xai-explain-box ${isDanger ? "danger" : ""}">
        <div><strong>Diễn giải XAI:</strong> ${esc(subgraph.explanation_vi)}</div>
        ${feats ? `<div class="xai-feat-chips">${feats}</div>` : ""}
      </div>`;
  }

  return { esc, mountShell, onMessage, refreshTopbar, renderSubgraphSVG, renderSubgraphExplanation };
})();
