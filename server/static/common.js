/* Shared Sidebar, Top KPI Bar, WebSocket client, and SVG XAI Subgraph Renderer for TNver5 Console */
const TN5 = (() => {
  const PAGES = [
    { path: "/fleet", label: "Fleet & Alerts", tag: "RO", pillClass: "ro" },
    { path: "/xai", label: "Multi-Domain XAI", tag: "RO", pillClass: "ro" },
    { path: "/privacy", label: "Privacy", tag: "RO", pillClass: "ro" },
    { path: "/incidents", label: "Incidents & RCA", tag: "RO", pillClass: "ro" },
    { path: "/retrain", label: "Sự cố & Gán nhãn", tag: "LABEL", pillClass: "studio" },
    { path: "/fl", label: "Flower FL", tag: "RO", pillClass: "ro" },
    { path: "/benchmark", label: "XAI Benchmark", tag: "RO", pillClass: "ro" },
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
          <p>Federated GAT · Graph XAI</p>
        </div>
        <div class="nav-section-label">Giám sát</div>
        ${PAGES.filter((p) => p.path !== "/retrain")
          .map(
            (p) => `
          <a class="nav-link ${p.path === activePath ? "active" : ""}" href="${p.path}">
            <span>${p.label}</span>
            <span class="nav-pill ${p.pillClass}">${p.tag}</span>
          </a>`
          )
          .join("")}
        <div class="nav-section-label">Phân tích</div>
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
          <div><strong style="color:#e2e8f0">Edge Nodes</strong></div>
          <div>• <a style="color:#38bdf8" href="http://${location.hostname}:8001" target="_blank">client1 :8001</a></div>
          <div>• <a style="color:#38bdf8" href="http://${location.hostname}:8002" target="_blank">client2 :8002</a></div>
          <div>• <a style="color:#38bdf8" href="http://${location.hostname}:8003" target="_blank">client3 :8003</a></div>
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
          return `<span class="chip red"><span class="dot red"></span>${esc(c.client_id)} · TẤN CÔNG</span>`;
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
      return `<div class="empty-state">Chưa có dữ liệu XAI.</div>`;
    }
    const uid = ++_svgUid;
    const nodes = subgraph.nodes;
    const edges = subgraph.edges || [];

    const suspects = nodes.filter((n) => n.role === "suspect_src");
    const hubs = nodes.filter((n) => n.role === "target_hub");
    const peers = nodes.filter((n) => n.role !== "suspect_src" && n.role !== "target_hub");
    height = Math.max(
      height,
      suspects.length * 90 + 44,
      hubs.length * 92 + 44,
      peers.length * 50 + 44
    );

    const pos = {};
    const nodeById = {};
    nodes.forEach((n) => {
      nodeById[n.id] = n;
    });
    const hubX = width * 0.55;
    const leftX = Math.max(82, width * 0.16);
    const rightX = Math.min(width - 66, width * 0.87);

    hubs.forEach((h, i) => {
      const gap = Math.max(90, (height - 84) / Math.max(1, hubs.length));
      const startY = height / 2 - ((hubs.length - 1) * gap) / 2;
      pos[h.id] = { x: hubX, y: startY + i * gap };
    });
    suspects.forEach((n, i) => {
      const gap = Math.max(88, (height - 80) / Math.max(1, suspects.length));
      const startY = height / 2 - ((suspects.length - 1) * gap) / 2;
      pos[n.id] = { x: leftX, y: startY + i * gap };
    });
    peers.forEach((n, i) => {
      const gap = Math.max(44, Math.min(54, (height - 64) / Math.max(1, peers.length)));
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

    const edgeKeys = new Set(edges.map((e) => `${e.source}->${e.target}`));
    const roleRadius = (id) => {
      const r = (nodeById[id] || {}).role;
      if (r === "target_hub") return 22;
      if (r === "suspect_src") return 20;
      return 11;
    };

    const placedLabels = [];
    const pickLabelPos = (mx, my, boxW, boxH) => {
      const cx = Math.max(boxW / 2 + 6, Math.min(width - boxW / 2 - 6, mx));
      const overlaps = (x, y) =>
        placedLabels.some(
          (b) => Math.abs(x - b.x) < (boxW + b.w) / 2 + 4 && Math.abs(y - b.y) < (boxH + b.h) / 2 + 3
        );
      for (const dy of [0, -21, 21, -42, 42]) {
        const cy = Math.max(boxH / 2 + 4, Math.min(height - boxH / 2 - 4, my + dy));
        if (!overlaps(cx, cy)) {
          placedLabels.push({ x: cx, y: cy, w: boxW, h: boxH });
          return { x: cx, y: cy };
        }
      }
      const fallbackY = Math.max(boxH / 2 + 4, Math.min(height - boxH / 2 - 4, my));
      placedLabels.push({ x: cx, y: fallbackY, w: boxW, h: boxH });
      return { x: cx, y: fallbackY };
    };

    const bgEdgeParts = [];
    const impEdgeParts = [];
    const impLabelParts = [];

    edges.forEach((e) => {
      const s = pos[e.source];
      const t = pos[e.target];
      if (!s || !t) return;

      let dPath = "";
      let mx = (s.x + t.x) / 2;
      let my = (s.y + t.y) / 2;

      if (e.source === e.target) {
        const r = roleRadius(e.source);
        dPath = `M ${(s.x - r * 0.6).toFixed(1)} ${(s.y - r).toFixed(1)} Q ${s.x.toFixed(1)} ${(s.y - r - 38).toFixed(1)} ${(s.x + r * 0.6).toFixed(1)} ${(s.y - r).toFixed(1)}`;
        mx = s.x;
        my = s.y - r - 22;
      } else {
        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.hypot(dx, dy) || 1;
        const sameCol = Math.abs(dx) < 16;
        const skipsHub =
          hubs.length > 0 &&
          ((s.x < hubX - 24 && t.x > hubX + 24) || (t.x < hubX - 24 && s.x > hubX + 24));
        const hasReverse = edgeKeys.has(`${e.target}->${e.source}`);

        let cx = (s.x + t.x) / 2;
        let cy = (s.y + t.y) / 2;
        if (sameCol) {
          const side = s.x > width * 0.7 ? -1 : 1;
          cx = s.x + side * 52;
        } else if (skipsHub) {
          const dir = cy <= height / 2 ? -1 : 1;
          cy = Math.max(20, Math.min(height - 20, cy + dir * 70));
        } else if (hasReverse) {
          const nx = -dy / dist;
          const ny = dx / dist;
          cx += nx * 24;
          cy += ny * 24;
        }

        const pStart = roleRadius(e.source);
        const pEnd = roleRadius(e.target) + 2;
        const v1x = cx - s.x, v1y = cy - s.y;
        const v1d = Math.hypot(v1x, v1y) || 1;
        const v2x = t.x - cx, v2y = t.y - cy;
        const v2d = Math.hypot(v2x, v2y) || 1;

        const x1 = s.x + (v1x / v1d) * pStart;
        const y1 = s.y + (v1y / v1d) * pStart;
        const x2 = t.x - (v2x / v2d) * pEnd;
        const y2 = t.y - (v2y / v2d) * pEnd;

        dPath = `M ${x1.toFixed(1)} ${y1.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
        mx = 0.25 * x1 + 0.5 * cx + 0.25 * x2;
        my = 0.25 * y1 + 0.5 * cy + 0.25 * y2;
      }

      if (e.is_important) {
        const imp = Number(e.importance || 0);
        const sw = (2.2 + imp * 2.2).toFixed(1);
        const tag = e.summary_tag || `${e.flow_count || 1} luồng · ${e.protocol || "TCP"} · XAI ${imp.toFixed(2)}`;
        const boxW = Math.max(110, tag.length * 5.7);
        const lbl = pickLabelPos(mx, my, boxW, 18);
        impEdgeParts.push(`
          <path d="${dPath}" fill="none" stroke="#ef4444" stroke-width="${sw}"
                marker-end="url(#arr-atk-${uid})" stroke-opacity="0.95"/>`);
        impLabelParts.push(`
          <g>
            <rect x="${(lbl.x - boxW / 2).toFixed(1)}" y="${(lbl.y - 9).toFixed(1)}" width="${boxW.toFixed(1)}" height="18" rx="5"
                  fill="#1f0a10" stroke="#ef4444" stroke-width="1"/>
            <text x="${lbl.x.toFixed(1)}" y="${(lbl.y + 3).toFixed(1)}" text-anchor="middle" fill="#fecaca" font-size="9" font-weight="700" font-family="Consolas,monospace">${esc(tag)}</text>
          </g>`);
      } else {
        const fc = e.flow_count || 1;
        bgEdgeParts.push(`
          <g>
            <path d="${dPath}" fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="4 3"
                  marker-end="url(#arr-bg-${uid})" stroke-opacity="0.65"/>
            <text x="${mx.toFixed(1)}" y="${(my - 4).toFixed(1)}" text-anchor="middle" fill="#64748b" font-size="8" font-family="Consolas,monospace">${fc} nền</text>
          </g>`);
      }
    });

    const edgeSvg = bgEdgeParts.join("") + impEdgeParts.join("");
    const labelSvg = impLabelParts.join("");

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
              <text x="${p.x.toFixed(1)}" y="${(p.y - 24).toFixed(1)}" text-anchor="middle" fill="#fca5a5" font-size="9" font-weight="800">${esc(String(n.role_label || "Nguồn tấn công").toUpperCase())}</text>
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

    const displayH = Math.min(height, 360);
    return `
      <div class="xai-legend">
        <span><strong style="color:#ef4444">●</strong> Nguồn tấn công</span>
        <span><strong style="color:#38bdf8">◆</strong> Gateway</span>
        <span><strong style="color:#64748b">●</strong> Nền</span>
        <span><strong style="color:#ef4444">━━▶</strong> Luồng chính</span>
      </div>
      <svg viewBox="0 0 ${width} ${height}" class="svg-box" style="height:${displayH}px;background:radial-gradient(circle at center,#0e172a,#060a14)">
        ${defs}
        ${edgeSvg}
        ${nodeSvg}
        ${labelSvg}
      </svg>`;
  }

  function renderSubgraphExplanation(subgraph, isDanger = true) {
    if (!subgraph || !subgraph.explanation_vi) return "";
    const feats = (subgraph.top_features || [])
      .map((f) => `<span class="feat-chip" title="${esc(f.hint || "")}">${esc(f.label_vi)}: ${esc(f.score_text)}</span>`)
      .join("");
    return `
      <div class="xai-explain-box ${isDanger ? "danger" : ""}">
        <div>${esc(subgraph.explanation_vi)}</div>
        ${feats ? `<div class="xai-feat-chips">${feats}</div>` : ""}
      </div>`;
  }

  return { esc, mountShell, onMessage, refreshTopbar, renderSubgraphSVG, renderSubgraphExplanation };
})();
