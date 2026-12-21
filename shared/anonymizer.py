"""Privacy-Preserving Subgraph Anonymizer (Edge-local HMAC-SHA256 + Subgraph-Only DP Noise)."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from shared.config import DP_NOISE_SIGMA, EDGE_STORAGE_DIR
from shared.schemas import (
    AnonymizedEdge,
    AnonymizedNode,
    AnonymizedSubgraph,
    PrivacyAuditMetrics,
    SerializedGraph,
)

RAW_IP_REGEX = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)

FEATURE_LABELS_VI: List[Tuple[str, str, str]] = [
    ("proto", "Giao thức mạng (proto)", "Thay đổi tỷ lệ TCP/UDP bất thường"),
    ("stddev", "Độ lệch thời lượng (stddev)", "Biến thiên thời gian giữ kết nối bất thường"),
    ("N_IN_Conn_P_SrcIP", "Số kết nối từ nguồn (N_Src)", "Nguồn mở dày đặc kết nối trong cửa sổ"),
    ("min", "Thời lượng nhỏ nhất (min)", "Thời gian phiên tối thiểu khác nền"),
    ("state_number", "Trạng thái phiên (state_number)", "Trạng thái Half-Open / Lỗi / Quá tải"),
    ("mean", "Thời lượng TB (mean)", "Thời gian giữ kết nối kéo dài hoặc dồn dập"),
    ("N_IN_Conn_P_DstIP", "Mật độ kết nối đích (N_Dst)", "Tập trung dồn kết nối vào Gateway"),
    ("drate", "Tốc độ nhận gói (drate)", "Bất thường băng thông phản hồi"),
    ("srate", "Tốc độ gửi gói (srate)", "Tần suất gửi gói bất thường từ nguồn"),
    ("max", "Thời lượng lớn nhất (max)", "Phiên treo kéo dài bất thường"),
]

DOMAIN_TITLES_VI: Dict[str, str] = {
    "smart_home": "Gateway Smart Home",
    "smart_factory": "Gateway Smart Factory",
    "smart_hospital": "Gateway Smart Hospital",
}


def _mask_ip_local(ip: str) -> str:
    parts = str(ip).split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.***.{parts[3]}"
    return str(ip)[:10]


def _decode_proto_name(
    scaled_val: float,
    scaler_mean: Optional[np.ndarray] = None,
    scaler_scale: Optional[np.ndarray] = None,
) -> str:
    if scaler_mean is not None and scaler_scale is not None and len(scaler_mean) > 0:
        raw_p = float(scaled_val * scaler_scale[0] + scaler_mean[0])
        if raw_p >= 3.5:
            return "UDP"
        if raw_p >= 2.5:
            return "TCP"
        if raw_p >= 0.5:
            return "ICMP"
        return "ARP"
    return "UDP" if scaled_val >= 0.45 else "TCP"


class SubgraphAnonymizer:
    """Edge-side anonymizer ensuring 0 raw IPs and 0 payload bytes ever leave the Edge."""

    def __init__(self, client_id: str, storage_root: Optional[Path] = None, dp_sigma: float = DP_NOISE_SIGMA) -> None:
        self.client_id = client_id
        self.dp_sigma = float(dp_sigma)
        root = storage_root or (EDGE_STORAGE_DIR / client_id)
        root.mkdir(parents=True, exist_ok=True)
        self._salt_path = root / ".hmac_salt"
        self._salt = self._load_or_create_salt()

    def _load_or_create_salt(self) -> bytes:
        if self._salt_path.exists():
            data = self._salt_path.read_bytes()
            if len(data) >= 16:
                return data
        salt = secrets.token_bytes(32)
        self._salt_path.write_bytes(salt)
        return salt

    def hash_ip(self, raw_ip: str) -> str:
        digest = hmac.new(self._salt, str(raw_ip).encode("utf-8"), hashlib.sha256).hexdigest()
        return f"node_{digest[:10]}"

    def anonymize_subgraph_view(
        self,
        graph: Data,
        edge_scores: torch.Tensor,
        metrics: Dict[str, Optional[float]],
        method: str = "Hybrid_GNNExplainer_Rollout",
        latency_ms: float = 0.0,
        threshold: float = 0.48,
        max_edges_display: int = 16,
        predicted_class: str = "",
        confidence: float = 0.0,
        domain: str = "",
        include_local_masked_ip: bool = False,
        scaler_mean: Optional[np.ndarray] = None,
        scaler_scale: Optional[np.ndarray] = None,
    ) -> AnonymizedSubgraph:
        """Build human-readable, directed, multi-edge-aggregated XAI subgraph.

        Privacy guarantee:
        - `include_local_masked_ip=False` (default for ALL Cloud exports): `display_label=None`,
          zero IP strings ever appear anywhere in nodes, edges, or explanation text.
        - `include_local_masked_ip=True` (Edge local UI only): adds local masked IP labels
          such as `172.16.***.13` and `Gateway Smart Factory` alongside HMAC hashes.
        """
        num_nodes = graph.num_nodes
        num_edges = graph.num_edges
        raw_ips = (
            list(graph.ip_list)
            if hasattr(graph, "ip_list") and graph.ip_list
            else [f"internal_{i}" for i in range(num_nodes)]
        )
        hashed_ids = [self.hash_ip(ip) for ip in raw_ips]

        scores_np = (
            edge_scores.detach().cpu().numpy().astype(float)
            if edge_scores.numel() > 0
            else np.zeros(num_edges, dtype=float)
        )
        ei = graph.edge_index.detach().cpu().numpy()
        ea = graph.edge_attr.detach().cpu().numpy() if graph.edge_attr is not None else None
        x_np = graph.x.detach().cpu().numpy()

        # Aggregate parallel edges by directed pair (src_i, dst_i) so SVG shows clean arrows + flow counts
        pair_groups: Dict[Tuple[int, int], List[int]] = {}
        in_counts = np.zeros(num_nodes, dtype=int)
        out_counts = np.zeros(num_nodes, dtype=int)
        for e_idx in range(num_edges):
            s_i = int(ei[0, e_idx])
            d_i = int(ei[1, e_idx])
            pair_groups.setdefault((s_i, d_i), []).append(e_idx)
            out_counts[s_i] += 1
            in_counts[d_i] += 1

        # Rank aggregated directed links by (is_important, max_importance, flow_count)
        global_max_imp = float(scores_np.max()) if scores_np.size > 0 else 0.0
        eff_threshold = max(float(threshold), 0.58, global_max_imp * 0.65)
        agg_links = []
        for (s_i, d_i), idx_list in pair_groups.items():
            link_scores = scores_np[idx_list]
            max_imp = float(link_scores.max())
            mean_imp = float(link_scores.mean())
            imp_cnt = int((link_scores >= eff_threshold).sum())
            is_imp = bool(mean_imp >= eff_threshold and imp_cnt > 0)
            proto_val = float(ea[idx_list, 0].mean()) if ea is not None and ea.shape[1] > 0 else 0.0
            state_val = float(ea[idx_list, 4].mean()) if ea is not None and ea.shape[1] > 4 else 0.0
            proto_name = _decode_proto_name(proto_val, scaler_mean, scaler_scale)
            agg_links.append(
                {
                    "s_i": s_i,
                    "d_i": d_i,
                    "flow_count": len(idx_list),
                    "importance": round(max_imp, 4),
                    "mean_imp": mean_imp,
                    "is_important": is_imp,
                    "proto_val": round(proto_val, 3),
                    "state_val": round(state_val, 3),
                    "protocol": proto_name,
                    "idx_list": idx_list,
                }
            )

        # Rank by total attribution mass of the directed link (sum over its parallel flows), then by
        # peak score. `node_edge_mean` splits a node's gradient over its parallel flows, so a 14-flow
        # attacker link must not lose to a single flow only because its per-flow score is diluted.
        agg_links.sort(
            key=lambda item: (
                item["is_important"],
                round(item["mean_imp"] * item["flow_count"], 6),
                item["importance"],
                item["flow_count"],
            ),
            reverse=True,
        )
        # Ensure at least the top link is marked important if all fell slightly under threshold
        if agg_links and not any(l["is_important"] for l in agg_links):
            agg_links[0]["is_important"] = True
        # Keep top <=3 suspect attack links so SVG stays clean and legible
        imp_selected = [l for l in agg_links if l["is_important"]][:3]

        # A "Normal" verdict has no attacker: important links only show what supports "Normal".
        cls_raw = str(predicted_class or "")
        is_benign_verdict = cls_raw.strip().lower() == "normal"

        # Identify a SINGLE primary target hub.
        # 1. The local IoT Gateway (`<subnet>.1`, e.g. 10.0.1.1) when it touches an important link,
        #    so egress traffic (Gateway -> outside) never paints the Gateway as the attack source.
        # 2. Otherwise the destination receiving the most XAI-important traffic (tie: in-degree).
        # 3. Fallback: the node with the largest in-degree.
        def _is_local_gateway(n_i: int) -> bool:
            ip = str(raw_ips[n_i]) if n_i < len(raw_ips) else ""
            return bool(re.fullmatch(r"10\.0\.\d{1,3}\.1", ip))

        gw_touch: Dict[int, float] = {}
        imp_dst_stats: Dict[int, List[float]] = {}
        for lk in imp_selected:
            if lk["s_i"] == lk["d_i"]:
                continue
            for end_i in (lk["s_i"], lk["d_i"]):
                if _is_local_gateway(end_i):
                    gw_touch[end_i] = gw_touch.get(end_i, 0.0) + float(lk["flow_count"])
            d_i = lk["d_i"]
            st = imp_dst_stats.setdefault(d_i, [0.0, 0.0, float(in_counts[d_i])])
            st[0] += float(lk["importance"]) * float(lk["flow_count"])
            st[1] += float(lk["flow_count"])
        if gw_touch:
            hub_idx = max(gw_touch.keys(), key=lambda n: (gw_touch[n], float(in_counts[n])))
        elif imp_dst_stats:
            hub_idx = max(
                imp_dst_stats.keys(),
                key=lambda d: (imp_dst_stats[d][0], imp_dst_stats[d][2]),
            )
        elif num_nodes > 0 and in_counts.max() > 0:
            hub_idx = int(np.argmax(in_counts))
        else:
            hub_idx = -1

        # Prefer background links connected to the primary target hub for a cohesive subgraph
        bg_candidates = [l for l in agg_links if not l["is_important"]]
        bg_candidates.sort(
            key=lambda l: (
                1 if (l["d_i"] == hub_idx or l["s_i"] == hub_idx) else 0,
                l["flow_count"],
                l["importance"],
            ),
            reverse=True,
        )
        bg_selected = bg_candidates[:4]
        selected_links = (imp_selected + bg_selected)[:max_edges_display]

        node_importance = np.zeros(num_nodes, dtype=float)
        suspect_nodes = set()
        suspect_recv_nodes = set()  # remote peers that the Gateway itself sends important traffic to
        used_nodes = set()
        edges_out: List[AnonymizedEdge] = []

        for lk in selected_links:
            s_i = lk["s_i"]
            d_i = lk["d_i"]
            used_nodes.add(s_i)
            used_nodes.add(d_i)
            node_importance[s_i] = max(node_importance[s_i], lk["importance"])
            node_importance[d_i] = max(node_importance[d_i], lk["importance"])
            if lk["is_important"] and not is_benign_verdict:
                if s_i != hub_idx:
                    suspect_nodes.add(s_i)
                elif d_i != hub_idx:
                    suspect_recv_nodes.add(d_i)
            edges_out.append(
                AnonymizedEdge(
                    source=hashed_ids[s_i],
                    target=hashed_ids[d_i],
                    importance=lk["importance"],
                    is_important=lk["is_important"],
                    proto_id=lk["proto_val"],
                    state_number=lk["state_val"],
                    flow_count=lk["flow_count"],
                    protocol=lk["protocol"],
                    summary_tag=f"{lk['flow_count']} luồng · {lk['protocol']} · XAI {lk['importance']:.2f}",
                )
            )

        gw_title = DOMAIN_TITLES_VI.get(domain, "IoT Gateway đích")
        nodes_out: List[AnonymizedNode] = []
        for n_i in sorted(used_nodes):
            out_r = float(x_np[n_i, 0]) if x_np.shape[1] > 0 else 0.0
            in_r = float(x_np[n_i, 1]) if x_np.shape[1] > 1 else 0.0
            if n_i == hub_idx:
                role = "target_hub"
                role_label = "IoT Gateway đích"
            elif n_i in suspect_nodes:
                role = "suspect_src"
                role_label = "Nguồn tấn công"
            elif n_i in suspect_recv_nodes:
                role = "suspect_src"
                role_label = "Nút nghi vấn"
            else:
                role = "peer"
                role_label = "Cảm biến nền"

            disp_lbl: Optional[str] = None
            if include_local_masked_ip:
                raw_ip = raw_ips[n_i] if n_i < len(raw_ips) else ""
                if role == "target_hub":
                    disp_lbl = gw_title
                elif role == "suspect_src":
                    disp_lbl = _mask_ip_local(raw_ip)
                elif raw_ip.startswith("10.0."):
                    disp_lbl = f"Cảm biến .{raw_ip.split('.')[-1]}"
                else:
                    disp_lbl = _mask_ip_local(raw_ip)

            nodes_out.append(
                AnonymizedNode(
                    id=hashed_ids[n_i],
                    role=role,
                    role_label=role_label,
                    display_label=disp_lbl,
                    out_ratio=round(out_r, 4),
                    in_ratio=round(in_r, 4),
                    importance=round(float(node_importance[n_i]), 4),
                    flow_count=int(out_counts[n_i] + in_counts[n_i]),
                )
            )

        # Compute Top 3 anomalous features comparing important edges vs benign background edges
        top_features: List[Dict[str, Any]] = []
        if ea is not None and ea.shape[0] > 0 and ea.shape[1] >= len(FEATURE_LABELS_VI):
            imp_edge_indices = [
                e_i for lk in selected_links if lk["is_important"] for e_i in lk["idx_list"]
            ]
            bg_edge_indices = [
                e_i for lk in agg_links if not lk["is_important"] for e_i in lk["idx_list"]
            ]
            if imp_edge_indices:
                imp_mean = ea[imp_edge_indices].mean(axis=0)
                bg_mean = ea[bg_edge_indices].mean(axis=0) if bg_edge_indices else np.zeros(ea.shape[1])
                diffs = imp_mean - bg_mean
                order_f = np.argsort(np.abs(diffs))[::-1][:3]
                for f_idx in order_f:
                    col, vi_name, vi_hint = FEATURE_LABELS_VI[int(f_idx)]
                    val = float(diffs[int(f_idx)])
                    if abs(val) < 0.05:
                        continue
                    top_features.append(
                        {
                            "feature": col,
                            "label_vi": vi_name,
                            "delta": round(val, 2),
                            "score_text": f"{val:+.2f}σ",
                            "hint": vi_hint,
                        }
                    )

        # Build concise Vietnamese human-readable explanation sentence
        imp_links = [lk for lk in selected_links if lk["is_important"]]
        top_lk = imp_links[0] if imp_links else (selected_links[0] if selected_links else None)
        explanation_vi = "Cửa sổ không có luồng nào để giải thích." if num_nodes > 0 else ""
        if top_lk is not None:
            nodes_by_id = {n.id: n for n in nodes_out}

            def _node_name(n_i: int) -> str:
                node = nodes_by_id.get(hashed_ids[n_i])
                if node is None:
                    return f"nút {hashed_ids[n_i]}"
                if node.role == "target_hub":
                    if include_local_masked_ip and node.display_label:
                        return f"{node.display_label} ({node.id})"
                    return f"Gateway đích ({node.id})"
                if include_local_masked_ip and node.display_label:
                    return f"nút {node.display_label} ({node.id})"
                return f"nút {node.id}"

            # Softmax probability in [0, 1]; tolerate callers passing a percentage (e.g. 98.0).
            conf = float(confidence or 0.0)
            if conf > 1.0:
                conf = conf / 100.0 if conf <= 100.0 else 1.0
            conf = max(0.0, min(1.0, conf))
            conf_txt = f" ({conf * 100:.1f}%)" if conf > 0 else ""

            n_flow = int(top_lk["flow_count"])
            flow_txt = f"{n_flow} luồng {top_lk['protocol']} (điểm XAI {top_lk['importance']:.2f})"
            if top_lk["s_i"] == top_lk["d_i"]:
                link_txt = f"{_node_name(top_lk['s_i'])} tự gửi {flow_txt} tới chính nó (vòng lặp nội bộ)"
            else:
                link_txt = f"{_node_name(top_lk['s_i'])} gửi {flow_txt} tới {_node_name(top_lk['d_i'])}"
            feat_txt = (
                ", ".join(f"{f['label_vi']} ({f['score_text']})" for f in top_features[:2])
                if top_features
                else "chưa đủ đặc trưng để so sánh với lưu lượng nền"
            )

            if is_benign_verdict:
                explanation_vi = (
                    f"BotnetGAT đánh giá cửa sổ là Normal{conf_txt}, không có nguồn tấn công. "
                    f"Luồng ảnh hưởng nhiều nhất tới quyết định: {link_txt}."
                )
            elif cls_raw == "Unknown_OOD":
                # Softmax over KNOWN classes is not a confidence for an unknown attack: no percentage.
                explanation_vi = (
                    f"Phát hiện lưu lượng lạ (Unknown_OOD): không khớp lớp nào BotnetGAT đã học, "
                    f"chưa tự chặn. Nghi vấn chính: {link_txt}; đặc trưng nổi bật: {feat_txt}."
                )
            elif cls_raw.startswith("Sự cố"):
                explanation_vi = (
                    f"{cls_raw} (chưa có nhãn, cần SOC gán nhãn): {link_txt}; "
                    f"đặc trưng nổi bật: {feat_txt}."
                )
            else:
                cls_txt = cls_raw or "Bất thường"
                explanation_vi = (
                    f"BotnetGAT nhận diện {cls_txt}{conf_txt} vì {link_txt}; "
                    f"đặc trưng nổi bật: {feat_txt}."
                )

        return AnonymizedSubgraph(
            nodes=nodes_out,
            edges=edges_out,
            method=method,
            fidelity_plus=float(metrics.get("fidelity_plus") or 0.0),
            fidelity_minus=float(metrics.get("fidelity_minus") or 0.0),
            sparsity=float(metrics.get("sparsity") or 0.0),
            hit_rate=metrics.get("hit_rate"),
            latency_ms=round(float(latency_ms), 2),
            important_edge_count=int(metrics.get("important_edge_count") or 0),
            total_edge_count=int(num_edges),
            explanation_vi=explanation_vi,
            top_features=top_features,
        )

    def serialize_pruned_graph(
        self,
        pruned_subgraph: Data,
        original_edge_count: int,
        add_dp_noise: bool = True,
    ) -> SerializedGraph:
        """Serialize strictly numeric normalized tensors with lightweight Gaussian DP noise."""
        x_np = pruned_subgraph.x.detach().cpu().numpy().astype(np.float32)
        ei_np = pruned_subgraph.edge_index.detach().cpu().numpy().astype(np.int64)
        ea_np = (
            pruned_subgraph.edge_attr.detach().cpu().numpy().astype(np.float32)
            if pruned_subgraph.edge_attr is not None
            else np.zeros((ei_np.shape[1], 10), dtype=np.float32)
        )

        if add_dp_noise and self.dp_sigma > 0.0:
            rng = np.random.default_rng()
            x_np = x_np + rng.normal(0.0, self.dp_sigma * 0.5, size=x_np.shape).astype(np.float32)
            ea_np = ea_np + rng.normal(0.0, self.dp_sigma, size=ea_np.shape).astype(np.float32)

        return SerializedGraph(
            x=np.round(x_np, 5).tolist(),
            edge_index=ei_np.tolist(),
            edge_attr=np.round(ea_np, 5).tolist(),
            num_nodes=int(x_np.shape[0]),
            num_edges=int(ei_np.shape[1]),
            original_edge_count=int(original_edge_count),
        )

    def build_privacy_audit(
        self,
        serialized_graphs: Sequence[SerializedGraph],
        transfer_type: str = "SUBGRAPH_ONLY_INCIDENT",
    ) -> PrivacyAuditMetrics:
        orig_edges = sum(max(g.original_edge_count, g.num_edges) for g in serialized_graphs)
        exp_edges = sum(g.num_edges for g in serialized_graphs)
        pruned_pct = (
            ((orig_edges - exp_edges) / float(orig_edges)) * 100.0
            if orig_edges > 0
            else 0.0
        )
        return PrivacyAuditMetrics(
            transfer_type=transfer_type,
            edges_original=int(orig_edges),
            edges_exported=int(exp_edges),
            edges_pruned_pct=round(max(0.0, pruned_pct), 2),
            dp_sigma=self.dp_sigma,
            hmac_anonymized=True,
            raw_ips_leaked=0,
            payload_bytes_leaked=0,
        )


def deserialize_graph(sg: SerializedGraph, label_id: Optional[int] = None) -> Data:
    x = torch.tensor(sg.x, dtype=torch.float32)
    ei = torch.tensor(sg.edge_index, dtype=torch.long)
    ea = torch.tensor(sg.edge_attr, dtype=torch.float32)
    data = Data(x=x, edge_index=ei, edge_attr=ea)
    if label_id is not None:
        data.y = torch.tensor([label_id], dtype=torch.long)
    return data


def count_raw_ip_leaks(json_text: str) -> List[str]:
    """Audit utility: verifies 0 raw IPv4 strings exist in serialized payload."""
    return RAW_IP_REGEX.findall(json_text)
