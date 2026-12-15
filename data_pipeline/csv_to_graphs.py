"""CSV -> Leakage-Free 3-Client PyG Graphs + Server Base Replay + Base Model Verification.

Reproduces Doan.ipynb Cells 2 & 3 verbatim so generated graphs align 100% with
`fed_gat_global_model_4cls.pth`.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from shared.config import (
    BASE_CLASS_NAMES,
    BASE_MODEL_PATH,
    CATEGORY_MAP,
    CLIENT_CONFIGS,
    CSV_USE_COLS,
    DATA_DIR,
    DEFAULT_CSV_PATH,
    EDGE_FEATURE_COLS,
    NUM_CLIENTS,
    PROJECT_ROOT,
    SEED,
    STAGED_GRAPHS_DIR,
)
from shared.gat_model import BotnetGAT, compute_file_sha256, load_model_checkpoint


def resolve_csv_path(csv_path: Optional[str | Path] = None) -> Path:
    """Resolve CSV path cleanly (supports explicit path, data/*.csv, or project root fallback)."""
    candidates: List[Path] = []
    if csv_path:
        p = Path(csv_path)
        candidates.append(p)
        if not p.is_absolute():
            candidates.append(PROJECT_ROOT / p)
            candidates.append(DATA_DIR / p.name)
            candidates.append(PROJECT_ROOT / p.name)
    else:
        candidates.append(DEFAULT_CSV_PATH)
        candidates.append(PROJECT_ROOT / DEFAULT_CSV_PATH.name)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()

    # Wildcard scan in data/ and root
    for search_dir in (DATA_DIR, PROJECT_ROOT):
        if search_dir.exists():
            matches = sorted(search_dir.glob("*.csv"))
            if matches:
                return matches[0].resolve()

    raise FileNotFoundError(
        f"CSV dataset not found. Checked: {[str(c) for c in candidates]}"
    )


def create_graph_from_window(
    window_df: pd.DataFrame,
    edge_cols: List[str],
    label_id: int,
    cat_name: str,
    noise_std: float = 0.15,
) -> Data:
    """Exact graph construction from Doan.ipynb Cell 3 (4 node features, 10 edge features)."""
    unique_ips = pd.concat([window_df["saddr"], window_df["daddr"]]).unique()
    ip_to_id = {ip: idx for idx, ip in enumerate(unique_ips)}

    src_nodes = window_df["saddr"].map(ip_to_id).values
    dst_nodes = window_df["daddr"].map(ip_to_id).values
    edge_index = torch.tensor(np.vstack([src_nodes, dst_nodes]), dtype=torch.long)

    raw_edges = window_df[edge_cols].values.astype(np.float32)
    jitter = np.random.normal(0, noise_std, size=raw_edges.shape).astype(np.float32)
    edge_attr = torch.tensor(raw_edges + jitter, dtype=torch.float32)

    num_nodes = len(unique_ips)
    num_edges_in_window = float(len(window_df))
    node_features = np.zeros((num_nodes, 4), dtype=np.float32)

    for ip, idx in ip_to_id.items():
        sent = window_df[window_df["saddr"] == ip]
        rcvd = window_df[window_df["daddr"] == ip]
        node_features[idx, 0] = len(sent) / num_edges_in_window
        node_features[idx, 1] = len(rcvd) / num_edges_in_window
        node_features[idx, 2] = float(sent["srate"].mean()) if len(sent) > 0 else 0.0
        node_features[idx, 3] = float(rcvd["drate"].mean()) if len(rcvd) > 0 else 0.0

    node_jitter = np.random.normal(0, noise_std * 0.5, size=node_features.shape).astype(
        np.float32
    )
    x = torch.tensor(node_features + node_jitter, dtype=torch.float32)

    y = torch.tensor([label_id], dtype=torch.long)
    edge_y = torch.tensor(window_df["attack"].values.astype(np.int64), dtype=torch.long)

    # Privacy-by-Design: never store raw IPv4 addresses (`ip_list`) in staged graph packages on Server.
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        edge_y=edge_y,
        cat_name=cat_name,
    )


@torch.no_grad()
def evaluate_model_on_graphs(
    model: BotnetGAT,
    graphs: List[Data],
    class_names: Optional[List[str]] = None,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Evaluate BotnetGAT on a list of PyG Data graphs."""
    names = list(class_names or BASE_CLASS_NAMES)
    if not graphs:
        return {"accuracy": 0.0, "macro_f1": 0.0, "macro_precision": 0.0, "macro_recall": 0.0, "num_graphs": 0}

    model.eval()
    loader = DataLoader(graphs, batch_size=32, shuffle=False)
    preds: List[int] = []
    targets: List[int] = []

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        pred = out.argmax(dim=-1)
        preds.extend(pred.cpu().numpy().tolist())
        targets.extend(batch.y.cpu().numpy().tolist())

    acc = float(accuracy_score(targets, preds) * 100.0)
    prec = float(precision_score(targets, preds, average="macro", zero_division=0) * 100.0)
    rec = float(recall_score(targets, preds, average="macro", zero_division=0) * 100.0)
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0) * 100.0)

    per_class: Dict[str, Dict[str, float]] = {}
    y_true_arr = np.array(targets)
    y_pred_arr = np.array(preds)
    for cid, cname in enumerate(names):
        mask = y_true_arr == cid
        if int(mask.sum()) > 0:
            per_class[cname] = {
                "support": int(mask.sum()),
                "accuracy": round(float((y_pred_arr[mask] == cid).mean() * 100.0), 2),
            }

    return {
        "accuracy": round(acc, 2),
        "macro_precision": round(prec, 2),
        "macro_recall": round(rec, 2),
        "macro_f1": round(f1, 2),
        "num_graphs": len(targets),
        "per_class": per_class,
        "classification_report": classification_report(
            targets,
            preds,
            labels=list(range(len(names))),
            target_names=names,
            digits=4,
            zero_division=0,
        ),
    }


def _safe_sample(df: pd.DataFrame, n: int, random_state: int) -> pd.DataFrame:
    if len(df) == 0:
        raise ValueError("Cannot sample from empty DataFrame.")
    replace = len(df) < n
    return df.sample(n=n, replace=replace, random_state=random_state)


def prepare_data_pipeline(
    csv_path: Optional[str | Path] = None,
    num_clients: int = NUM_CLIENTS,
    output_dir: Optional[str | Path] = None,
    base_model_path: Optional[str | Path] = None,
    train_norm_per_client: int = 110,
    train_atk_per_class: int = 70,
    test_norm_per_client: int = 26,
    test_atk_per_class: int = 18,
    max_attack_rows_per_class: int = 30000,
    seed: int = SEED,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Read raw CSV -> clean -> split across 3 Clients (no leakage) -> build PyG graphs -> verify base model."""

    def log(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    resolved_csv = resolve_csv_path(csv_path)
    out_dir = Path(output_dir) if output_dir else STAGED_GRAPHS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(base_model_path) if base_model_path else BASE_MODEL_PATH

    log(f"Reading CSV: {resolved_csv}")
    with open(resolved_csv, "r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline()
    sep_char = ";" if ";" in header_line else ","

    df_full = pd.read_csv(
        resolved_csv, sep=sep_char, usecols=CSV_USE_COLS, low_memory=False
    )
    df_full.dropna(subset=CSV_USE_COLS, inplace=True)

    # Filter exact 4 base classes (drop Theft / other labels)
    df_normal = df_full[df_full["category"] == "Normal"]
    attack_cats = ["DDoS", "DoS", "Reconnaissance"]
    attack_parts = []
    for cat in attack_cats:
        group = df_full[df_full["category"] == cat]
        if len(group) == 0:
            raise ValueError(f"CSV is missing required attack category: {cat}")
        attack_parts.append(
            group.sample(min(len(group), max_attack_rows_per_class), random_state=seed)
        )

    df_raw = pd.concat([df_normal] + attack_parts, ignore_index=True)
    del df_full

    le_proto = LabelEncoder()
    df_raw["proto"] = le_proto.fit_transform(df_raw["proto"].astype(str))
    proto_mapping = {str(cls).lower(): int(idx) for idx, cls in enumerate(le_proto.classes_)}

    df_raw["cat_id"] = df_raw["category"].map(CATEGORY_MAP).astype(int)
    raw_counts = {str(k): int(v) for k, v in df_raw["category"].value_counts().items()}
    log(f"Cleaned {len(df_raw):,} flows across 4 classes: {raw_counts}")

    # Step 2: Partition across 3 clients (Normal shuffled evenly, Attacks sorted by seq)
    norm_all = (
        df_raw[df_raw["cat_id"] == 0]
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    norm_client_splits = [
        norm_all.iloc[idx].reset_index(drop=True)
        for idx in np.array_split(np.arange(len(norm_all)), num_clients)
    ]

    client_train_atk: Dict[int, Dict[int, pd.DataFrame]] = {c: {} for c in range(num_clients)}
    client_test_atk: Dict[int, Dict[int, pd.DataFrame]] = {c: {} for c in range(num_clients)}

    for cat_id, _ in [(1, "DDoS"), (2, "DoS"), (3, "Reconnaissance")]:
        grp = df_raw[df_raw["cat_id"] == cat_id].sort_values("seq").reset_index(drop=True)
        grp_indices = np.array_split(np.arange(len(grp)), num_clients)
        for c_idx in range(num_clients):
            part = grp.iloc[grp_indices[c_idx]].reset_index(drop=True)
            cut = max(1, int(len(part) * 0.75))
            client_train_atk[c_idx][cat_id] = part.iloc[:cut].copy()
            client_test_atk[c_idx][cat_id] = part.iloc[cut:].copy()

    # Step 3: Per-client StandardScaler (TRAIN ONLY -> zero leakage) & graph generation
    random.seed(seed)
    np.random.seed(seed)

    client_keys = sorted(CLIENT_CONFIGS.keys())[:num_clients]
    per_client_manifest: Dict[str, Any] = {}
    all_test_graphs: List[Data] = []
    all_client_scalers: List[Tuple[np.ndarray, np.ndarray]] = []
    server_replay_train: List[Data] = []
    server_replay_val: List[Data] = []
    normal_edge_samples: List[np.ndarray] = []

    for c_idx in range(num_clients):
        cid_str = client_keys[c_idx] if c_idx < len(client_keys) else f"client{c_idx + 1}"
        c_norm = norm_client_splits[c_idx].reset_index(drop=True)
        cut_n = max(1, int(len(c_norm) * 0.75))
        train_norm = c_norm.iloc[:cut_n].copy().reset_index(drop=True)
        test_norm = c_norm.iloc[cut_n:].copy().reset_index(drop=True)

        scaler = StandardScaler()
        fit_parts = [_safe_sample(train_norm[EDGE_FEATURE_COLS], 1000, random_state=seed)]
        for atk_id in [1, 2, 3]:
            fit_parts.append(
                _safe_sample(client_train_atk[c_idx][atk_id][EDGE_FEATURE_COLS], 400, random_state=seed)
            )
        scaler.fit(pd.concat(fit_parts, ignore_index=True))
        all_client_scalers.append(
            (scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32))
        )

        train_norm[EDGE_FEATURE_COLS] = scaler.transform(train_norm[EDGE_FEATURE_COLS])
        test_norm[EDGE_FEATURE_COLS] = scaler.transform(test_norm[EDGE_FEATURE_COLS])
        for atk_id in [1, 2, 3]:
            client_train_atk[c_idx][atk_id][EDGE_FEATURE_COLS] = scaler.transform(
                client_train_atk[c_idx][atk_id][EDGE_FEATURE_COLS]
            )
            client_test_atk[c_idx][atk_id][EDGE_FEATURE_COLS] = scaler.transform(
                client_test_atk[c_idx][atk_id][EDGE_FEATURE_COLS]
            )

        normal_edge_samples.append(train_norm[EDGE_FEATURE_COLS].values.astype(np.float32))

        splits_cfg = [
            ("train", train_norm, client_train_atk[c_idx], train_norm_per_client, train_atk_per_class),
            ("test", test_norm, client_test_atk[c_idx], test_norm_per_client, test_atk_per_class),
        ]

        client_graphs: List[Data] = []
        client_test_only: List[Data] = []

        for split_name, s_norm, s_atk_dict, n_norm_g, n_each_atk_g in splits_cfg:
            split_graphs: List[Data] = []

            # 1. Normal graphs (y = 0)
            for i in range(n_norm_g):
                win_size = random.randint(35, 50)
                w_df = _safe_sample(s_norm, win_size, random_state=c_idx * 5000 + i)
                if i % 7 == 0:
                    rand_cid = random.choice([1, 2, 3])
                    spike = _safe_sample(
                        s_atk_dict[rand_cid],
                        random.randint(1, 2),
                        random_state=c_idx * 7000 + i,
                    ).copy()
                    spike["attack"] = 0
                    w_df = pd.concat([w_df.iloc[: -len(spike)], spike], ignore_index=True)

                g = create_graph_from_window(w_df, EDGE_FEATURE_COLS, label_id=0, cat_name="Normal")
                g.split = split_name
                split_graphs.append(g)

            # 2. Attack graphs (y = 1, 2, 3)
            for atk_id, cname in [(1, "DDoS"), (2, "DoS"), (3, "Reconnaissance")]:
                s_atk = s_atk_dict[atk_id]
                step = max(1, (len(s_atk) - 30) // max(1, n_each_atk_g))
                for i in range(n_each_atk_g):
                    win_size = random.randint(35, 50)
                    num_atk = random.randint(3, 7) if (i % 5 < 2) else random.randint(8, 22)
                    num_atk = min(num_atk, len(s_atk))
                    num_bg = max(1, win_size - num_atk)

                    start_atk = (i * step) % max(1, len(s_atk) - num_atk + 1)
                    atk_part = s_atk.iloc[start_atk : start_atk + num_atk]
                    if len(atk_part) < num_atk:
                        atk_part = _safe_sample(s_atk, num_atk, random_state=c_idx * 8000 + i)
                    bg_part = _safe_sample(
                        s_norm, num_bg, random_state=c_idx * 9000 + atk_id * 500 + i
                    )

                    mixed_window = pd.concat([atk_part, bg_part], ignore_index=True)
                    g = create_graph_from_window(
                        mixed_window, EDGE_FEATURE_COLS, label_id=atk_id, cat_name=cname
                    )
                    g.split = split_name
                    split_graphs.append(g)

            random.shuffle(split_graphs)
            client_graphs.extend(split_graphs)
            if split_name == "test":
                client_test_only.extend(split_graphs)

        client_file = out_dir / f"client_{c_idx + 1}_graphs.pt"
        torch.save(client_graphs, client_file)
        file_sha = compute_file_sha256(client_file)
        all_test_graphs.extend(client_test_only)

        # Contribute a small balanced public subset to server_base_replay.pt (anonymized, no raw IPs)
        train_by_cls: Dict[int, List[Data]] = {0: [], 1: [], 2: [], 3: []}
        test_by_cls: Dict[int, List[Data]] = {0: [], 1: [], 2: [], 3: []}
        for g in client_graphs:
            g_pub = Data(
                x=g.x.clone(),
                edge_index=g.edge_index.clone(),
                edge_attr=g.edge_attr.clone(),
                y=g.y.clone(),
                edge_y=g.edge_y.clone(),
                cat_name=g.cat_name,
                split=g.split,
            )
            bucket = train_by_cls if g.split == "train" else test_by_cls
            bucket[int(g.y.item())].append(g_pub)

        for cls_id in [0, 1, 2, 3]:
            server_replay_train.extend(train_by_cls[cls_id][:16])  # 16 * 3 = 48 / class -> 192 train
            server_replay_val.extend(test_by_cls[cls_id][:8])  # 8 * 3 = 24 / class -> 96 val

        n_train = sum(1 for g in client_graphs if g.split == "train")
        n_test = sum(1 for g in client_graphs if g.split == "test")
        per_client_manifest[cid_str] = {
            "client_index": c_idx + 1,
            "domain": CLIENT_CONFIGS.get(cid_str, {}).get("domain", f"domain_{c_idx + 1}"),
            "graph_file": _to_portable_path(client_file, out_dir),
            "filename": client_file.name,
            "sha256": file_sha,
            "total_graphs": len(client_graphs),
            "train_graphs": n_train,
            "test_graphs": n_test,
            "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
            "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
        }
        log(f"Built {cid_str}: {len(client_graphs)} graphs ({n_train} train / {n_test} test)")

    # Save Server Base Reference Replay (public 4-class anti-forgetting dataset)
    random.shuffle(server_replay_train)
    random.shuffle(server_replay_val)
    replay_path = out_dir / "server_base_replay.pt"
    torch.save(
        {
            "train": server_replay_train,
            "val": server_replay_val,
            "class_names": list(BASE_CLASS_NAMES),
        },
        replay_path,
    )
    replay_sha = compute_file_sha256(replay_path)

    # Reference global scaler (average of the 3 train scalers) + Normal baseline stats for RCA Z-scores
    ref_mean = np.mean([s[0] for s in all_client_scalers], axis=0)
    ref_scale = np.mean([s[1] for s in all_client_scalers], axis=0)

    norm_all_scaled = np.concatenate(normal_edge_samples, axis=0)
    normal_feature_stats = {
        col: {
            "mean": round(float(norm_all_scaled[:, i].mean()), 6),
            "std": round(float(max(norm_all_scaled[:, i].std(), 0.25)), 6),
        }
        for i, col in enumerate(EDGE_FEATURE_COLS)
    }

    # Verify fed_gat_global_model_4cls.pth immediately on the generated test graphs!
    base_eval: Dict[str, Any] = {}
    if model_path.exists():
        log(f"Verifying base 4-class model: {model_path.name}")
        model, ckpt_info = load_model_checkpoint(model_path, device="cpu")
        global_eval = evaluate_model_on_graphs(model, all_test_graphs, BASE_CLASS_NAMES)
        replay_eval = evaluate_model_on_graphs(model, server_replay_val, BASE_CLASS_NAMES)
        per_client_eval: Dict[str, Any] = {}
        for cid_str, info in per_client_manifest.items():
            c_path = _resolve_portable_path(info["graph_file"], out_dir, info.get("filename"))
            c_graphs = torch.load(c_path, weights_only=False)
            c_test = [g for g in c_graphs if getattr(g, "split", "test") == "test"]
            ev = evaluate_model_on_graphs(model, c_test, BASE_CLASS_NAMES)
            per_client_eval[cid_str] = {
                "accuracy": ev["accuracy"],
                "macro_f1": ev["macro_f1"],
                "num_graphs": ev["num_graphs"],
            }
        base_eval = {
            "model_path": _to_portable_path(model_path, out_dir),
            "model_sha256": ckpt_info["sha256"],
            "global_test": {
                k: v for k, v in global_eval.items() if k != "classification_report"
            },
            "classification_report": global_eval.get("classification_report", ""),
            "server_replay_val": {
                "accuracy": replay_eval["accuracy"],
                "macro_f1": replay_eval["macro_f1"],
                "num_graphs": replay_eval["num_graphs"],
            },
            "per_client_test": per_client_eval,
        }
        log(
            f"Base 4-Class Model Verified -> Global Test Acc: {global_eval['accuracy']:.2f}% | "
            f"Macro F1: {global_eval['macro_f1']:.2f}%"
        )

    manifest: Dict[str, Any] = {
        "csv_path": _to_portable_path(resolved_csv, out_dir),
        "seed": seed,
        "num_clients": num_clients,
        "class_names": list(BASE_CLASS_NAMES),
        "edge_feature_cols": list(EDGE_FEATURE_COLS),
        "raw_flow_counts": raw_counts,
        "proto_mapping": proto_mapping,
        "reference_scaler": {
            "mean": [round(float(v), 6) for v in ref_mean],
            "scale": [round(float(v), 6) for v in ref_scale],
        },
        "normal_feature_stats": normal_feature_stats,
        "clients": per_client_manifest,
        "server_base_replay": {
            "path": _to_portable_path(replay_path, out_dir),
            "filename": replay_path.name,
            "sha256": replay_sha,
            "train_graphs": len(server_replay_train),
            "val_graphs": len(server_replay_val),
        },
        "base_model_verification": base_eval,
    }

    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    resolved = _resolve_manifest_paths(manifest, out_dir)
    resolved["manifest_path"] = str(manifest_path)
    return resolved


def _to_portable_path(path: Path, staged_dir: Path) -> str:
    """Convert a path to a portable POSIX relative string (never hardcode drive letters)."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    try:
        return resolved.relative_to(staged_dir.resolve()).as_posix()
    except ValueError:
        return resolved.name


def _resolve_portable_path(
    raw_path: Optional[str],
    staged_dir: Path,
    fallback_filename: Optional[str] = None,
) -> Path:
    """Resolve a manifest path across machines/OSes (supports relative, staged_dir, or legacy absolute)."""
    candidates: List[Path] = []
    if raw_path:
        norm_raw = str(raw_path).replace("\\", "/")
        p = Path(raw_path)
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.append(PROJECT_ROOT / norm_raw)
            candidates.append(staged_dir / norm_raw)
        candidates.append(staged_dir / Path(norm_raw).name)
        candidates.append(PROJECT_ROOT / Path(norm_raw).name)
    if fallback_filename:
        candidates.append(staged_dir / fallback_filename)
    for c in candidates:
        if c.exists():
            return c.resolve()
    if fallback_filename:
        return (staged_dir / fallback_filename).resolve()
    if raw_path:
        p = Path(str(raw_path).replace("\\", "/"))
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    return staged_dir.resolve()


def _resolve_manifest_paths(manifest: Dict[str, Any], staged_dir: Path) -> Dict[str, Any]:
    """Return a copy of manifest with all file paths resolved for the current machine."""
    out = json.loads(json.dumps(manifest))
    if out.get("csv_path"):
        out["csv_path"] = str(_resolve_portable_path(out["csv_path"], staged_dir))
    for _, c_info in out.get("clients", {}).items():
        fname = c_info.get("filename") or (
            Path(str(c_info.get("graph_file", "")).replace("\\", "/")).name or None
        )
        c_info["graph_file"] = str(
            _resolve_portable_path(c_info.get("graph_file"), staged_dir, fallback_filename=fname)
        )
        if fname:
            c_info["filename"] = fname
    replay = out.get("server_base_replay")
    if isinstance(replay, dict):
        rfname = replay.get("filename") or "server_base_replay.pt"
        replay["path"] = str(
            _resolve_portable_path(replay.get("path"), staged_dir, fallback_filename=rfname)
        )
        replay["filename"] = rfname
    bmv = out.get("base_model_verification")
    if isinstance(bmv, dict) and bmv.get("model_path"):
        bmv["model_path"] = str(
            _resolve_portable_path(
                bmv["model_path"], PROJECT_ROOT, fallback_filename=BASE_MODEL_PATH.name
            )
        )
    return out


def load_dataset_manifest(staged_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    base_dir = Path(staged_dir or STAGED_GRAPHS_DIR)
    path = base_dir / "dataset_manifest.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _resolve_manifest_paths(raw, base_dir)
