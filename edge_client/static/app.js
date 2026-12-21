(function () {
  const esc = (s) =>
    String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");

  function meter(label, text, pct, warn = 60, crit = 80) {
    const cls = pct >= crit ? "red" : pct >= warn ? "amber" : "";
    return `<div class="meter-row"><div class="meter-lbl"><span>${label}</span><span class="mono">${text}</span></div><div class="track"><div class="fill ${cls}" style="width:${Math.min(100, pct)}%"></div></div></div>`;
  }

  /**
   * Directed Left-to-Right Human-Readable XAI Subgraph Renderer (Edge Local View).
   * - Suspect attacker nodes on the LEFT (red pulsing glow + masked IP + HMAC hash)
   * - Target IoT Gateway hub in the CENTER-RIGHT (cyan diamond/shield + domain name)
   * - Benign background sensors on the RIGHT/BOTTOM (gray subtle nodes + dashed arrows)
   * - Aggregated directed edges with arrowheads & clear labels ("14 luồng · TCP · XAI 0.96")
   */
  function renderSubgraph(sub) {
    if (!sub || !sub.nodes || sub.nodes.length === 0) {
      return `<div style="padding:108px 16px;text-align:center;color:#64748b;font-size:12.5px">Chưa có dữ liệu XAI.</div>`;
    }
    const W = 580;
    const nodes = sub.nodes || [];
    const edges = sub.edges || [];

    const suspects = nodes.filter((n) => n.role === "suspect_src");
    const hubs = nodes.filter((n) => n.role === "target_hub");
    const peers = nodes.filter((n) => n.role !== "suspect_src" && n.role !== "target_hub");
    const H = Math.max(
      265,
      suspects.length * 96 + 48,
      hubs.length * 98 + 48,
      peers.length * 52 + 44
    );

    const pos = {};
    const nodeById = {};
    nodes.forEach((n) => {
      nodeById[n.id] = n;
    });
    const hubX = 332;
    // Hub at center-right with generous vertical spacing
    if (hubs.length > 0) {
      const gap = Math.max(94, (H - 88) / Math.max(1, hubs.length));
      const startY = H / 2 - ((hubs.length - 1) * gap) / 2;
      hubs.forEach((h, i) => {
        pos[h.id] = { x: hubX, y: startY + i * gap };
      });
    }
    // Attackers clearly aligned on the LEFT column with zero vertical overlap
    suspects.forEach((n, i) => {
      const gap = Math.max(92, (H - 84) / Math.max(1, suspects.length));
      const startY = H / 2 - ((suspects.length - 1) * gap) / 2;
      pos[n.id] = { x: 96, y: startY + i * gap };
    });
    // Benign background sensors arrayed neatly on the RIGHT column
    peers.forEach((n, i) => {
      const gap = Math.max(44, Math.min(54, (H - 64) / Math.max(1, peers.length)));
      const startY = H / 2 - ((peers.length - 1) * gap) / 2;
      pos[n.id] = { x: 508, y: startY + i * gap };
    });

    const defs = `
      <defs>
        <marker id="edge-arr-atk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#ef4444"/>
        </marker>
        <marker id="edge-arr-bg" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 2 L 10 5 L 0 8 z" fill="#475569"/>
        </marker>
      </defs>`;

    const edgeKeys = new Set(edges.map((e) => `${e.source}->${e.target}`));
    const roleRadius = (id) => {
      const r = (nodeById[id] || {}).role;
      if (r === "target_hub") return 23;
      if (r === "suspect_src") return 22;
      return 11;
    };

    const placedLabels = [];
    const pickLabelPos = (mx, my, boxW, boxH) => {
      const cx = Math.max(boxW / 2 + 6, Math.min(W - boxW / 2 - 6, mx));
      const overlaps = (x, y) =>
        placedLabels.some(
          (b) => Math.abs(x - b.x) < (boxW + b.w) / 2 + 4 && Math.abs(y - b.y) < (boxH + b.h) / 2 + 3
        );
      for (const dy of [0, -22, 22, -44, 44]) {
        const cy = Math.max(boxH / 2 + 4, Math.min(H - boxH / 2 - 4, my + dy));
        if (!overlaps(cx, cy)) {
          placedLabels.push({ x: cx, y: cy, w: boxW, h: boxH });
          return { x: cx, y: cy };
        }
      }
      const fallbackY = Math.max(boxH / 2 + 4, Math.min(H - boxH / 2 - 4, my));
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
        dPath = `M ${(s.x - r * 0.6).toFixed(1)} ${(s.y - r).toFixed(1)} Q ${s.x.toFixed(1)} ${(s.y - r - 40).toFixed(1)} ${(s.x + r * 0.6).toFixed(1)} ${(s.y - r).toFixed(1)}`;
        mx = s.x;
        my = s.y - r - 24;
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
          const side = s.x > W * 0.7 ? -1 : 1;
          cx = s.x + side * 54;
        } else if (skipsHub) {
          const dir = cy <= H / 2 ? -1 : 1;
          cy = Math.max(22, Math.min(H - 22, cy + dir * 74));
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
        const sw = (2.4 + imp * 2.2).toFixed(1);
        const tag = e.summary_tag || `${e.flow_count || 1} luồng · ${e.protocol || "TCP"} · XAI ${imp.toFixed(2)}`;
        const boxW = Math.max(118, tag.length * 6.0);
        const lbl = pickLabelPos(mx, my, boxW, 19);
        impEdgeParts.push(`
          <path d="${dPath}" fill="none" stroke="#ef4444" stroke-width="${sw}"
                marker-end="url(#edge-arr-atk)" stroke-opacity="0.95"/>`);
        impLabelParts.push(`
          <g>
            <rect x="${(lbl.x - boxW / 2).toFixed(1)}" y="${(lbl.y - 9.5).toFixed(1)}" width="${boxW.toFixed(1)}" height="19" rx="5"
                  fill="#1f0a10" stroke="#ef4444" stroke-width="1"/>
            <text x="${lbl.x.toFixed(1)}" y="${(lbl.y + 3).toFixed(1)}" text-anchor="middle" fill="#fecaca" font-size="9.5" font-weight="700" font-family="Consolas,monospace">${esc(tag)}</text>
          </g>`);
      } else {
        const fc = e.flow_count || 1;
        bgEdgeParts.push(`
          <g>
            <path d="${dPath}" fill="none" stroke="#475569" stroke-width="1.2" stroke-dasharray="4 3"
                  marker-end="url(#edge-arr-bg)" stroke-opacity="0.65"/>
            <text x="${mx.toFixed(1)}" y="${(my - 4).toFixed(1)}" text-anchor="middle" fill="#64748b" font-size="8.5" font-family="Consolas,monospace">${fc} luồng nền</text>
          </g>`);
      }
    });

    const edgeSvg = bgEdgeParts.join("") + impEdgeParts.join("");
    const labelSvg = impLabelParts.join("");

    const nodeSvg = nodes
      .map((n) => {
        const p = pos[n.id];
        if (!p) return "";
        const mainLbl = n.display_label || n.id;
        const subHash = n.display_label ? n.id : "";
        if (n.role === "suspect_src") {
          return `
            <g>
              <circle cx="${p.x}" cy="${p.y}" r="22" fill="rgba(239,68,68,0.20)" stroke="rgba(239,68,68,0.55)" stroke-width="1.5"/>
              <circle cx="${p.x}" cy="${p.y}" r="13" fill="#ef4444" stroke="#fee2e2" stroke-width="2"/>
              <text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="#ffffff" font-size="11" font-weight="800">!</text>
              <text x="${p.x}" y="${p.y - 26}" text-anchor="middle" fill="#fca5a5" font-size="9.5" font-weight="800">${esc(String(n.role_label || "Nguồn tấn công").toUpperCase())}</text>
              <text x="${p.x}" y="${p.y + 34}" text-anchor="middle" fill="#ffffff" font-size="10.5" font-weight="700" font-family="Consolas,monospace">${esc(mainLbl)}</text>
              ${subHash ? `<text x="${p.x}" y="${p.y + 46}" text-anchor="middle" fill="#94a3b8" font-size="8.5" font-family="Consolas,monospace">${esc(subHash)}</text>` : ""}
            </g>`;
        }
        if (n.role === "target_hub") {
          return `
            <g>
              <rect x="${p.x - 18}" y="${p.y - 18}" width="36" height="36" rx="9" fill="#0284c7" stroke="#7dd3fc" stroke-width="2.2"/>
              <text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="#ffffff" font-size="10" font-weight="800">GW</text>
              <text x="${p.x}" y="${p.y - 24}" text-anchor="middle" fill="#7dd3fc" font-size="9.5" font-weight="800">IOT GATEWAY ĐÍCH</text>
              <text x="${p.x}" y="${p.y + 32}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="700">${esc(mainLbl)}</text>
              ${subHash ? `<text x="${p.x}" y="${p.y + 44}" text-anchor="middle" fill="#64748b" font-size="8.5" font-family="Consolas,monospace">${esc(subHash)}</text>` : ""}
            </g>`;
        }
        return `
          <g>
            <circle cx="${p.x}" cy="${p.y}" r="8" fill="#475569" stroke="#94a3b8" stroke-width="1.5"/>
            <text x="${p.x}" y="${p.y + 19}" text-anchor="middle" fill="#94a3b8" font-size="9" font-family="Consolas,monospace">${esc(mainLbl)}</text>
          </g>`;
      })
      .join("");

    const displayH = Math.min(H, 360);
    return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:${displayH}px;display:block">${defs}${edgeSvg}${nodeSvg}${labelSvg}</svg>`;
  }

  window.unblockIP = async function (target) {
    try {
      const res = await fetch("/api/mitigation/unblock", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target }),
      });
      if (res.ok) {
        const stRes = await fetch("/api/state");
        if (stRes.ok) render(await stRes.json());
      }
    } catch (_) {}
  };

  const TRAIN_STATUS = {
    TRAINING: ["Đang train", "amber"],
    WAITING_SERVER: ["Chờ Cloud kiểm định", "cyan"],
    UPDATED: ["Đã cập nhật", "green"],
    NOT_PUBLISHED: ["Không phát hành", "red"],
  };
  const UPDATE_SOURCE = {
    flower_rollout: "Rollout (Flower)",
    ws_http_sync: "Rollout (HTTP)",
    auto_sync: "Tự đồng bộ",
    recover_sync: "Khôi phục",
  };
  const fmtPct = (v) => (v == null ? "-" : `${Number(v).toFixed(2)}%`);

  function renderTraining(lt) {
    const badge = document.getElementById("train-status-badge");
    const info = document.getElementById("train-session-info");
    const body = document.getElementById("train-body");
    const upd = document.getElementById("train-updates");
    if (!badge || !body) return;
    const sessions = (lt && lt.sessions) || [];
    const sess = sessions[0];
    if (!sess) {
      badge.textContent = "Chờ trọng số mới";
      badge.className = "badge cyan";
      info.innerHTML = "Client tự train khi Cloud gán nhãn sự cố và gửi trọng số mới. Dữ liệu train không rời khỏi Edge.";
      body.innerHTML = `<tr><td colspan="8" style="text-align:center;color:#64748b;padding:18px">Chưa có phiên train.</td></tr>`;
    } else {
      const [txt, cls] = TRAIN_STATUS[sess.status] || [sess.status, "cyan"];
      badge.textContent = txt;
      badge.className = `badge ${cls}`;
      const modeTxt = sess.mode === "fcil"
        ? `Học lớp mới <strong>${esc(sess.target_class || "?")}</strong>${sess.incident_id ? ` (${esc(sess.incident_id)})` : ""}`
        : "FedAvg định kỳ";
      const roleTxt = sess.role === "victim"
        ? "Client nạn nhân — có mẫu lớp mới cục bộ"
        : "Client đồng hành — giữ kiến thức lớp cũ";
      info.innerHTML = `${modeTxt} · v${sess.version_from} → <strong>v${sess.version_to}</strong> · ${roleTxt} · Vòng ${sess.current_round || 0}/${sess.total_rounds || "?"} × ${sess.local_epochs || "?"} epoch`;
      const rows = sess.rows || [];
      body.innerHTML = rows.length === 0
        ? `<tr><td colspan="8" style="text-align:center;color:#64748b;padding:18px">Đang chuẩn bị dữ liệu cục bộ...</td></tr>`
        : rows.map((r, i) => {
            const prev = i > 0 ? rows[i - 1].loss : null;
            const d = prev == null || r.loss == null ? null : Number(r.loss) - Number(prev);
            const dTxt = d == null ? "-" : `<span class="${d <= 0 ? "delta-down" : "delta-up"}">${d > 0 ? "+" : ""}${d.toFixed(4)}</span>`;
            const rowCls = r.epoch === 1 && i > 0 ? "round-start" : "";
            return `<tr class="${rowCls}"><td class="mono">${r.step}</td><td class="mono">${r.round}</td><td class="mono">${r.epoch}</td><td class="mono"><strong>${r.loss == null ? "-" : Number(r.loss).toFixed(4)}</strong></td><td class="mono">${dTxt}</td><td class="mono">${fmtPct(r.train_acc)}</td><td class="mono">${fmtPct(r.test_acc)}</td><td class="mono">${fmtPct(r.new_cls_acc)}</td></tr>`;
          }).join("");
    }
    const ups = (lt && lt.model_updates) || [];
    upd.innerHTML = ups.length === 0
      ? ""
      : `<strong style="color:#e2e8f0">Cập nhật phiên bản:</strong> ` +
        ups.map((u) => `<span class="upd mono">${esc((u.timestamp || "").slice(11, 19))} → v${u.version} (${esc(UPDATE_SOURCE[u.source] || u.source)}, ${u.swap_ms} ms)</span>`).join("");
  }

  function render(st) {
    const t = st.telemetry || {};
    const mits = t.active_mitigations || [];
    const alertLvl = t.alert_level || (st.status === "AFFECTED_ISOLATED" ? "ISOLATED" : mits.length > 0 ? "DEFENDING" : "HEALTHY");

    // 1. Body tint + Dynamic 2-tier Red/Amber Alert Banner
    document.body.classList.remove("state-isolated", "state-attack", "state-defending");
    const banner = document.getElementById("alert-banner");
    const cardGw = document.getElementById("card-gateway");
    const cardXai = document.getElementById("card-xai");
    const cardMit = document.getElementById("card-mitigation");
    [cardGw, cardXai, cardMit].forEach((el) => el && el.classList.remove("alert-red", "alert-amber"));

    if (alertLvl === "ISOLATED") {
      document.body.classList.add("state-isolated");
      cardGw && cardGw.classList.add("alert-red");
      banner.className = "alert-banner isolated";
      banner.innerHTML = `
        <div><span class="pulse-dot"></span><strong>SỰ CỐ CÔ LẬP (${esc(st.client_id)})</strong> · 503: ${t.http_503_count} · Lock: ${t.account_locked ? "423" : "No"} · Drop: ${t.telemetry_drop_pct}% · Đã gửi Subgraph ẩn danh về Cloud.</div>`;
    } else if (alertLvl === "UNDER_ATTACK") {
      document.body.classList.add("state-attack");
      cardMit && cardMit.classList.add("alert-red");
      const secs = t.seconds_since_attack != null ? ` (${Math.round(t.seconds_since_attack)}s)` : "";
      const srcStr = t.last_attack_source_masked ? ` · <code>${esc(t.last_attack_source_masked)}</code>` : "";
      banner.className = "alert-banner attack";
      banner.innerHTML = `
        <div><span class="pulse-dot"></span><strong>TẤN CÔNG: ${esc(t.last_attack_class || "ATTACK")}</strong>${srcStr}${secs} · Đã chặn <strong>${t.mitigated_total || 0}</strong> gói (200 OK).</div>
        ${mits.length > 0 ? `<button class="btn-unblock-all" onclick="unblockIP(null)">Gỡ chặn (${mits.length})</button>` : ""}`;
    } else if (alertLvl === "DEFENDING") {
      document.body.classList.add("state-defending");
      cardMit && cardMit.classList.add("alert-amber");
      banner.className = "alert-banner defending";
      banner.innerHTML = `
        <div><strong>🛡 ĐANG CHẶN</strong> · <strong>${mits.length} IP</strong> trong Blocklist (${t.mitigated_total || 0} gói).</div>
        <button class="btn-unblock-all" onclick="unblockIP(null)">Gỡ tất cả</button>`;
    } else {
      banner.className = "alert-banner";
      banner.innerHTML = "";
    }

    // 2. Header & Status Chips
    document.getElementById("edge-title").textContent = `${st.display_name} (${st.client_id})`;
    document.getElementById("edge-sub").textContent = `Gateway :${st.gateway_port} · ${st.local_graph_count} đồ thị (${st.local_train_count}/${st.local_test_count}) · ${st.mitigation_mode}`;

    let statusChipHtml = `<span class="chip green">● HEALTHY</span>`;
    let gwPillText = "Ổn định";
    let gwPillCls = "green";
    if (alertLvl === "ISOLATED") {
      statusChipHtml = `<span class="chip red"><span class="pulse-dot"></span>ISOLATED</span>`;
      gwPillText = "CÔ LẬP";
      gwPillCls = "red";
    } else if (alertLvl === "UNDER_ATTACK") {
      statusChipHtml = `<span class="chip red"><span class="pulse-dot"></span>TẤN CÔNG</span>`;
      gwPillText = "ĐANG CHẶN";
      gwPillCls = "red";
    } else if (alertLvl === "DEFENDING") {
      statusChipHtml = `<span class="chip amber">🛡 CHẶN (${mits.length} IP)</span>`;
      gwPillText = "PHÒNG THỦ";
      gwPillCls = "amber";
    }
    const gwPill = document.getElementById("gw-live-pill");
    gwPill.textContent = gwPillText;
    gwPill.className = `badge ${gwPillCls}`;

    document.getElementById("edge-chips").innerHTML = `
      ${statusChipHtml}
      <span class="chip cyan">Model v${st.model_version} (${(st.class_names || []).join(", ")})</span>
      <span class="chip ${st.flower_connected ? "green" : "red"}">Flower gRPC: ${st.flower_connected ? "CONNECTED" : "WAIT"}</span>
      ${st.scapy_sniffer_active ? '<span class="chip green">Scapy L3/L4: ON</span>' : ""}
    `;

    // 3. Gateway Meters & Counters
    document.getElementById("gw-meters").innerHTML =
      meter("TCP Connection Pool", `${t.conn_pool_active}/${t.conn_pool_max} (${t.conn_pool_pct}%)`, t.conn_pool_pct) +
      meter("POST Body Buffer", `${t.body_buffer_active}/${t.body_buffer_max} (${t.body_buffer_pct}%)`, t.body_buffer_pct) +
      meter("UDP Telemetry Drop", `${t.telemetry_drop_pct}% (Q:${t.udp_queue_depth}/${t.udp_queue_max})`, t.telemetry_drop_pct, 15, 35) +
      meter("CPU Load", `${t.cpu_load_pct}%`, t.cpu_load_pct, 70, 90);

    document.getElementById("gw-counters").innerHTML = `
      <div>HTTP 200: <strong style="color:#86efac">${t.http_200_count}</strong></div>
      <div>HTTP 503: <strong style="color:${t.http_503_count > 0 ? '#ef4444' : '#fca5a5'}">${t.http_503_count}</strong></div>
      <div>Auth Lock: <strong style="color:${t.account_locked ? '#ef4444' : '#86efac'}">${t.account_locked ? '423 LOCKED' : 'OK'}</strong></div>
      <div>404/5s: <strong>${t.http_404_5s}</strong></div>
      <div>SQLi/500: <strong style="color:${t.injection_hits_5s > 0 ? '#ef4444' : '#e2e8f0'}">${t.injection_hits_5s}</strong></div>
      <div>Mitigated: <strong style="color:#38bdf8">${t.mitigated_total}</strong></div>
    `;

    // 4. Upgraded XAI Subgraph + Metrics + Vietnamese Explanation Box
    const latest = st.latest_subgraph;
    const sub = latest ? latest.subgraph : null;
    document.getElementById("xai-box").innerHTML = renderSubgraph(sub);

    const xaiBadge = document.getElementById("xai-class-badge");
    if (latest) {
      xaiBadge.textContent = `${latest.predicted_class} (${(Number(latest.confidence || 0) * 100).toFixed(1)}%)`;
      xaiBadge.className = `badge ${latest.is_ood || latest.predicted_class !== "Normal" ? "red" : "green"}`;
    } else {
      xaiBadge.textContent = "Chờ cảnh báo";
      xaiBadge.className = "badge cyan";
    }

    document.getElementById("xai-metrics").innerHTML = sub
      ? `
        <div><div class="muted">Fidelity+ (↑)</div><strong style="color:${Number(sub.fidelity_plus || 0) >= 0.30 ? '#86efac' : '#fde68a'}">${Number(sub.fidelity_plus || 0).toFixed(3)}</strong></div>
        <div><div class="muted">Fidelity- (↓)</div><strong style="color:${Number(sub.fidelity_minus || 0) <= 0.15 ? '#86efac' : '#fde68a'}">${Number(sub.fidelity_minus || 0).toFixed(3)}</strong></div>
        <div><div class="muted">Sparsity</div><strong style="color:#38bdf8">${Number(sub.sparsity || 0).toFixed(1)}%</strong></div>
        <div><div class="muted">Độ trễ XAI</div><strong style="color:#fde68a">${Number(sub.latency_ms || 0).toFixed(1)} ms</strong></div>`
      : `<div style="grid-column:1/-1;color:#64748b">Chờ dữ liệu XAI...</div>`;

    const explainEl = document.getElementById("xai-explain");
    if (sub && sub.explanation_vi) {
      const feats = (sub.top_features || [])
        .map((f) => `<span class="feat-chip" title="${esc(f.hint || "")}">${esc(f.label_vi)}: ${esc(f.score_text)}</span>`)
        .join("");
      explainEl.innerHTML = `
        <div class="xai-explain-box ${latest && latest.predicted_class !== 'Normal' ? 'danger' : ''}">
          <div><strong>${esc(sub.method)}</strong> (${sub.important_edge_count}/${sub.total_edge_count} cạnh) — ${esc(sub.explanation_vi)}</div>
          ${feats ? `<div class="xai-feat-chips">${feats}</div>` : ""}
        </div>`;
    } else {
      explainEl.innerHTML = "";
    }

    // 5. Active Mitigation Blocklist with 1-click Unblock per IP & Unblock All
    const btnAll = document.getElementById("btn-unblock-all");
    btnAll.style.display = mits.length > 0 ? "inline-block" : "none";
    document.getElementById("mit-body").innerHTML =
      mits.length === 0
        ? `<tr><td colspan="6" style="text-align:center;color:#64748b;padding:18px">Chưa có IP bị chặn.</td></tr>`
        : mits
            .map(
              (m) => `
            <tr class="row-attack">
              <td class="mono"><strong>${esc(m.ip_masked)}</strong></td>
              <td><span class="badge red">${esc(m.attack_class)}</span></td>
              <td>${esc(m.mode)}</td>
              <td class="mono"><strong>${m.blocked_count}</strong></td>
              <td class="mono">${(m.confidence * 100).toFixed(1)}%</td>
              <td><button class="btn-unblock" onclick="unblockIP('${esc(m.ip_masked)}')">Gỡ chặn</button></td>
            </tr>`
            )
            .join("");

    // 6. Inference Log Table with Red Highlighting for Attack Rows
    const dets = st.recent_detections || [];
    const atkCnt = dets.filter((d) => d.predicted_class !== "Normal").length;
    document.getElementById("det-summary").textContent =
      atkCnt > 0 ? `${atkCnt} cảnh báo / ${dets.length} cửa sổ` : `${dets.length} cửa sổ`;
    document.getElementById("det-body").innerHTML =
      dets.length === 0
        ? `<tr><td colspan="5" style="text-align:center;color:#64748b;padding:18px">Chưa có dữ liệu.</td></tr>`
        : dets
            .slice(0, 15)
            .map((d) => {
              const isAtk = d.predicted_class !== "Normal";
              const rowCls = d.is_ood ? "row-ood" : isAtk ? "row-attack" : "";
              const predHtml = isAtk
                ? `<span class="badge ${d.is_ood ? 'amber' : 'red'}">${esc(d.predicted_class)}</span>`
                : `<strong>Normal</strong>`;
              return `<tr class="${rowCls}"><td class="mono">${esc((d.timestamp || "").slice(11, 19))}</td><td>${predHtml}</td><td>${d.is_ood ? '<span class="badge amber">OOD</span>' : "In-Dist"}</td><td class="mono">${d.behavior_dist}</td><td>${d.mitigated ? '<span class="badge green">BLOCKED</span>' : "-"}</td></tr>`;
            })
            .join("");

    // 7. Local training session & convergence table
    renderTraining(st.local_training);
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state") render(msg.data);
        else fetch("/api/state").then((r) => r.json()).then(render);
      } catch (_) {}
    };
    ws.onclose = () => setTimeout(connect, 2500);
  }
  fetch("/api/state").then((r) => r.json()).then(render);
  setInterval(() => fetch("/api/state").then((r) => r.json()).then(render).catch(() => {}), 2000);
  connect();
})();
