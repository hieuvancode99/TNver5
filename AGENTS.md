---
description: Core engineering, XAI, privacy, FCIL, and Windows testing guardrails for TNver5.
---

# TNver5 Project Guardrails

## 1. Fix Code First When Requested
- When the user asks to resolve/fix technical issues, implement actual code fixes whenever cleanly feasible instead of substituting documentation-only disclaimers. Only fall back to documentation caveats when a fix is impossible or after explicit user confirmation.

## 2. Graph XAI & Fidelity Standards
- Always use standard Yuan et al. (TPAMI 2022) / PyG definitions in `shared/xai_engine.py`, UI, tests, and reports:
  - `Fidelity+` (↑, higher is better) = `P(y=c* | G) - P(y=c* | G \ G_S)` (Necessity)
  - `Fidelity-` (↓, lower / closer to 0 is better) = `P(y=c* | G) - P(y=c* | G_S)` (Sufficiency)
- Keep `BotnetGAT.encode_graph(..., edge_weight=...)` masking `node_edge_mean`, `GATv2Conv` `edge_attr`, and single-graph node pooling during explanation mode while leaving default inference (`edge_weight=None`) and `fed_gat_global_model_4cls.pth` weights untouched.
- Never label baseline-blended `Hybrid_Rollout` (35% GATv2 attention + 65% `NORMAL_STD_BASELINE` distance) as pure Attention Rollout; keep `Pure_Attention_Rollout`, `Hybrid_Rollout`, and `Dual-Objective GNNExplainer` clearly separated. The project uses exactly 2 XAI families (Attention Rollout + GNNExplainer); `Edge_GradXInput` was removed (2026-12-21: ~0% of its score fell on the real attacker in live windows).
- Keep `extract_important_subgraph` and `extract_top_source_ips` free of double-blending (`blend_baseline=False` by default); use `Hybrid_Rollout` at the Edge for both In-Distribution attacks and OOD unknown attacks, and GNNExplainer blended 50/50 with `Hybrid_Rollout` for incident reports.

## 3. Privacy & Data Invariants
- Never store `ip_list` or raw IPv4 strings in Server-side staged `.pt` files (`data/staged_graphs/client_*_graphs.pt`, `server_base_replay.pt`). `ip_list` must only exist in Edge RAM during live `IoTGateway` / `LiveFlowGraphExtractor` processing.
- Describe Gaussian noise (`sigma=0.05`) honestly as DP-inspired feature perturbation unless L2 sensitivity clipping and formal `(ε, δ)` accounting are implemented.

## 4. Portability, FCIL Stability & Windows Testing
- Keep `flwr==1.40.0` pinned in `requirements.txt` (`server/fl_strategy.py` uses Flower 1.40.0 `grpc_bidi` internal API).
- Never write machine-specific absolute paths (e.g. `D:\...`) into `data/staged_graphs/dataset_manifest.json`; store portable POSIX relative paths and resolve them dynamically in `load_dataset_manifest()`.
- In `edge_client/fl_worker.py` (`_fit_fcil_retrain`: FCIL training runs only on the Edge Clients; the Cloud does 0 gradient steps), keep shared projection layers (`classifier.0/1`) at a lower learning rate (`0.20 * head_lr`) than `classifier.4`, with strong LwF/weight-anchor regularization, to prevent base 4-class forgetting during `4 -> 5 -> 6` expansion.
- Run tests with `python -m pytest -v` (not bare `pytest`, which misses workspace root on `sys.path`). When allocating ephemeral ports for TCP+UDP tests on Windows, bind `SOCK_DGRAM` port `0` first to avoid Hyper-V UDP reserved-port `WinError 10013`.
- For `.docx` thesis updates in this environment (`python-docx` is not installed), patch `word/document.xml` surgically using Python `zipfile` + `xml.etree.ElementTree` (skipping `^ns\d+$` namespace prefixes and writing to a new filename if Word holds a file lock) so PTIT QĐ 449 formatting and embedded figures remain intact.
