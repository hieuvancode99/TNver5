# MÃ MERMAID CHUẨN CÁC SƠ ĐỒ KIẾN TRÚC VÀ LUỒNG XỬ LÝ CỦA BÁO CÁO TNVER5 (NHÓM M10)

Tài liệu này lưu trữ mã nguồn Mermaid chuẩn cho toàn bộ 8 sơ đồ kỹ thuật (`Sơ đồ 2.1` đến `Sơ đồ 3.3`) được nhúng trong quyển báo cáo Đồ án Tốt nghiệp `BCBV_M10_TNver5.docx`, hỗ trợ nhóm thực hiện chỉnh sửa hoặc xuất lại ảnh vector khi cần thiết.

---

## 1. SƠ ĐỒ 2.1: Kiến trúc tổng thể hệ thống TNver5 trên 3 miền IoT

```mermaid
flowchart TB
    subgraph CLOUD["TẦNG TRUNG TÂM — CLOUD MONITORING & RETRAINING SERVER"]
        WEB["Cloud Web Console (:8000) - 7 trang tách biệt"]
        RCA["IncidentAnalyzer & ServerRetrainer (Z-score, MITRE, LwF, Gate)"]
        FL["PersistentFlowerCoordinator (:8080) - Chế độ 1 & Chế độ 2"]
        CLI["Công cụ dòng lệnh socctl (13 lệnh quản trị)"]
        DB[("PostgreSQL 16 Docker (:5432) - 10 bảng ORM tnver5_soc")]
        WEB --> RCA
        CLI --> WEB
        RCA --> DB
        FL --> DB
    end

    subgraph EDGE1["MIỀN 1 — CLIENT 1 (smart_home)"]
        GW1["IoT Gateway (:9001 TCP/UDP) + Surgical Mitigation"]
        DW1["BotnetGAT + DualSpaceOOD + Hybrid XAI + HMAC Anonymizer"]
        UI1["Edge Read-Only Monitor (:8001)"]
        GW1 --> DW1 --> UI1
    end

    subgraph EDGE2["MIỀN 2 — CLIENT 2 (smart_factory)"]
        GW2["IoT Gateway (:9002 TCP/UDP) + Surgical Mitigation"]
        DW2["BotnetGAT + DualSpaceOOD + Hybrid XAI + HMAC Anonymizer"]
        UI2["Edge Read-Only Monitor (:8002)"]
        GW2 --> DW2 --> UI2
    end

    subgraph EDGE3["MIỀN 3 — CLIENT 3 (smart_hospital)"]
        GW3["IoT Gateway (:9003 TCP/UDP) + Surgical Mitigation"]
        DW3["BotnetGAT + DualSpaceOOD + Hybrid XAI + HMAC Anonymizer"]
        UI3["Edge Read-Only Monitor (:8003)"]
        GW3 --> DW3 --> UI3
    end

    DW1 -- "Subgraph-Only Privacy (0 IP thô)" --> RCA
    DW2 -- "Heartbeat & Cảnh báo ẩn danh" --> WEB
    DW3 -- "Heartbeat & Cảnh báo ẩn danh" --> WEB
    FL -- "FedAvg & Targeted Rollout (--only-healthy)" --> DW2
    FL -- "FedAvg & Targeted Rollout (--only-healthy)" --> DW3
```

---

## 2. SƠ ĐỒ 2.2: Lược đồ thực thể liên kết (ERD) 10 bảng dữ liệu ORM trên PostgreSQL 16

```mermaid
erDiagram
    CLIENTS ||--o{ ALERT_EVENTS : "ghi nhận cảnh báo"
    CLIENTS ||--o{ XAI_SUBGRAPHS : "lưu đồ thị giải thích"
    CLIENTS ||--o{ PRIVACY_AUDITS : "kiểm toán 0 IP thô"
    CLIENTS ||--o{ INCIDENTS : "phát sinh sự cố"
    CLIENTS ||--o{ XAI_BENCHMARKS : "đo kiểm độ trễ"
    INCIDENTS ||--o{ RETRAIN_RUNS : "kích hoạt huấn luyện lại"
    RETRAIN_RUNS ||--o{ RETRAIN_EPOCHS : "ghi 15 epoch"
    MODEL_VERSIONS ||--o{ FL_ROUNDS : "phiên bản tham chiếu"

    CLIENTS {
        string client_id PK
        string domain
        string status
        int model_version
        int local_graph_count
        boolean flower_connected
    }
    INCIDENTS {
        string incident_id PK
        string client_id FK
        string status
        string trigger_type
        string assigned_label
        string mitigation_family
    }
    RETRAIN_RUNS {
        int id PK
        string incident_id FK
        int target_version
        float base_4cls_acc
        float new_cls_acc
        boolean gate_passed
    }
    RETRAIN_EPOCHS {
        int id PK
        int run_id FK
        int epoch
        float loss
        float overall_acc
    }
    PRIVACY_AUDITS {
        int id PK
        string client_id FK
        int edges_original
        int edges_exported
        float edges_pruned_pct
        int raw_ips_leaked
    }
    MODEL_VERSIONS {
        int version PK
        string sha256
        string origin_source
    }
    FL_ROUNDS {
        int id PK
        int round_number
        int model_version FK
        float avg_loss
        float global_acc
    }
    ALERT_EVENTS {
        int id PK
        string client_id FK
        string event_type
        boolean is_ood
    }
    XAI_SUBGRAPHS {
        int id PK
        string client_id FK
        string method
        float fidelity_plus
        float sparsity
    }
    XAI_BENCHMARKS {
        int id PK
        string client_id FK
        string method
        float edge_latency_ms
        float cloud_e2e_ms
    }
```

---

## 3. SƠ ĐỒ 2.3: Kiến trúc mạng BotnetGAT và mở rộng đầu ra động `4 -> 5 -> K` lớp

```mermaid
flowchart LR
    X["Đặc trưng nút X (|V| x 4)"] --> NE["Linear(4 -> 64) + ELU"]
    E["Đặc trưng cạnh E (|E| x 10)"] --> EE["Linear(10 -> 64) + Trung bình bậc nút"]
    NE --> CAT["Ghép [64 || 64] -> 128 chiều + Dropout(0.1)"]
    EE --> CAT
    CAT --> G1["GATv2Conv 1 (128 -> 64 x 4 đầu, edge_dim=10) + LayerNorm(256)"]
    G1 --> G2["GATv2Conv 2 (256 -> 64 x 1 đầu, edge_dim=10) + LayerNorm(64)"]
    G2 --> POOL["Dual Pooling: global_mean_pool || global_max_pool (128 chiều)"]
    POOL --> OOD["Không gian nhúng nguyên mẫu OOD z_G (128 chiều)"]
    POOL --> CLS["MLP Classifier: Linear(128->64) + LN + ELU + Linear(64->K) mở rộng động"]
```

---

## 4. SƠ ĐỒ 2.4: Máy trạng thái sức khỏe Nút Biên và cơ chế điều kiện kép

```mermaid
stateDiagram-v2
    [*] --> HEALTHY
    HEALTHY --> HEALTHY: "Lưu lượng Normal hoặc Tấn công đã biết (Surgical Mitigation, giữ HTTP 200 OK)"
    HEALTHY --> AFFECTED_ISOLATED: "Thỏa điều kiện kép: [Suy giảm tài nguyên thật trên Gateway] AND [Đồ thị Unknown_OOD]"
    AFFECTED_ISOLATED --> AFFECTED_ISOLATED: "Từ chối Flower fit() cục bộ + Gửi báo cáo Subgraph-Only Privacy (0 IP thô)"
    AFFECTED_ISOLATED --> RECOVERING: "Lệnh socctl recover sau khi đã tiêm phòng các miền khỏe mạnh"
    RECOVERING --> HEALTHY: "Làm sạch hàng đợi Gateway + Đồng bộ nóng mô hình v(N) mới nhất"
```

---

## 5. SƠ ĐỒ 2.5: Trình tự phát hiện sự cố, huấn luyện lại và tiêm phòng mục tiêu đa miền

```mermaid
sequenceDiagram
    participant C1 as "Client 1 (smart_home - Bị nạn)"
    participant SRV as "Cloud Server (:8000 / :8080)"
    participant C23 as "Client 2 & Client 3 (Khỏe mạnh)"

    Note over C1: Tấn công lạ gây HTTP 503 + OOD
    C1->>C1: Chuyển sang AFFECTED_ISOLATED (cấm fit() cục bộ)
    C1->>SRV: Gửi IncidentReport Subgraph-Only Privacy (cắt tỉa cạnh nền, HMAC-SHA256, 0 IP thô)
    SRV->>SRV: Phân tích RCA Z-score + Đối chiếu MITRE ATT&CK
    SRV->>SRV: Khâu ghép nền Normal công khai + Retrain LwF (15 epoch) + Kiểm định Gate (>=95%, >=90%)
    SRV->>C23: Targeted Rollout (--only-healthy): [SKIP] Client 1, [PUSH] Model v(N) + Nguyên mẫu
    C23->>SRV: Cập nhật nóng Copy-on-Write (~20 ms) + Kết quả Local FedEval (80 đồ thị Test)
    Note over C23: Cùng tấn công đó đánh sang Client 2 & 3 -> Nhận diện ID + Surgical Mitigation (200 OK)
    SRV->>C1: Lệnh socctl recover client1 -> Khôi phục HEALTHY & đồng bộ lên Model v(N)
```

---

## 6. SƠ ĐỒ 3.1: Pipeline đồ thị hóa không rò rỉ dữ liệu cho 3 miền

```mermaid
flowchart LR
    CSV["UNSW Bot-IoT CSV (90.477 luồng, 4 lớp gốc)"] --> SPLIT["Chia đều 3 miền theo seq + Tách 75% Train / 25% Test"]
    SPLIT --> SC["Khớp StandardScaler riêng trên tập Train từng Client"]
    SC --> C1["client_1_graphs.pt (400 đồ thị: 320 Train / 80 Test)"]
    SC --> C2["client_2_graphs.pt (400 đồ thị: 320 Train / 80 Test)"]
    SC --> C3["client_3_graphs.pt (400 đồ thị: 320 Train / 80 Test)"]
    C1 --> REP["server_base_replay.pt (192 Train / 96 Val, 0 IP thô)"]
    C2 --> REP
    C3 --> REP
```

---

## 7. SƠ ĐỒ 3.2: Kiến trúc đa luồng và kho mô hình Copy-on-Write tại Nút Biên

```mermaid
flowchart LR
    GW["IoTGateway (:9001..9003 TCP/UDP)"] --> EXT["LiveFlowGraphExtractor (Cửa sổ 35-50 luồng)"]
    SCAPY["OptionalScapySniffer (L3/L4 TCP SYN)"] --> EXT
    EXT --> T1["Luồng 1: DefenseWorker (Suy luận + OOD + XAI + Mitigation)"]
    STORE["ThreadSafeModelStore (Snapshot Copy-on-Write)"] --> T1
    T2["Luồng 2: EdgeFlowerClient (Flower gRPC :8080)"] -- "Hoán đổi nguyên tử" --> STORE
    T1 --> UI["Edge Read-Only Monitor (:8001..8003)"]
```

---

## 8. SƠ ĐỒ 3.3: Kiến trúc phân tách giao diện Cloud Web Console 7 trang và 3 Edge UI

```mermaid
flowchart TB
    subgraph CONSOLE["Cloud Monitoring & Retraining Web Console (:8000)"]
        P1["/fleet (Chỉ đọc)"]
        P2["/xai (Chỉ đọc)"]
        P3["/privacy (Chỉ đọc)"]
        P4["/incidents (Chỉ đọc)"]
        P5["/fl (Chỉ đọc)"]
        P6["/benchmark (Chỉ đọc)"]
        P7["/retrain (Điều hành gán nhãn, Retrain, Deploy, Recover)"]
    end
    E1["Edge Read-Only UI Client 1 (:8001)"] --> CONSOLE
    E2["Edge Read-Only UI Client 2 (:8002)"] --> CONSOLE
    E3["Edge Read-Only UI Client 3 (:8003)"] --> CONSOLE
```
