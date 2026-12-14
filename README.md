# TNver5 — Federated BotnetGAT + Graph XAI & Proactive Multi-Domain IoT Defense (M10)

Hệ thống giám sát và phòng thủ xâm nhập IoT đa miền chạy trên kiến trúc **1 Cloud Monitoring & Retraining Server + 3 Edge Clients** (`smart_home`, `smart_factory`, `smart_hospital`), tích hợp:
- Mô hình **Federated `BotnetGAT`** khớp 100% `fed_gat_global_model_4cls.pth` (`NODE_DIM=4`, `EDGE_DIM=10`, `HIDDEN_DIM=64`, Dual Pooling 128-dim), hỗ trợ mở rộng động `4 -> 5 -> 6 -> ... -> K` lớp bảo toàn trọng số lớp cũ.
- **Pipeline đồ thị hóa từ CSV không rò rỉ dữ liệu** (`data_pipeline/csv_to_graphs.py`) chia đều cho 3 Client + tập chuẩn `server_base_replay.pt`.
- **Hybrid Graph XAI** (`GNNExplainer` + `Attention Rollout`) đo `Fidelity+`, `Fidelity-`, `Sparsity`, `HitRate` và **so sánh thời gian sinh giải thích Edge (1-thread) vs Cloud Compute vs Cloud End-to-End** (`socctl benchmark-xai`).
- **Subgraph-Only Privacy**: Dùng XAI cắt tỉa cạnh nội bộ bình thường theo `Sparsity`, băm IP bằng `HMAC-SHA256` (salt cục bộ tại Edge), 0 byte payload, cộng nhiễu DP nhẹ (`sigma=0.05`).
- **Flower (`flwr`) gRPC 2 Chế độ (`:8080`)**: Chế độ 1 (`FedAvg` trên Client `HEALTHY`) & Chế độ 2 (Targeted Rollout + Local Federated Evaluation bỏ qua Client `AFFECTED_ISOLATED`).
- **Lưu trữ quan hệ PostgreSQL 16 (Docker)** với 9 bảng qua SQLAlchemy 2.x + xuất báo cáo CSV/JSON (`socctl export-report`).
- **Cloud Console 7 trang kiểu Microservice (`:8000`)**: 6 trang giám sát Read-Only (`/fleet`, `/xai`, `/privacy`, `/incidents`, `/fl`, `/benchmark`) + 1 trang điều hành huấn luyện lại (`/retrain`), tuyệt đối không có nút giả lập sự kiện.

---

## 1. Kiến trúc Cổng Dịch vụ

| Thành phần | Cổng | Vai trò |
| :--- | :--- | :--- |
| PostgreSQL 16 (Docker) | `:5432` | Lưu trữ bền vững 9 bảng quan hệ (`tnver5_soc`) |
| Cloud Monitoring Server | `:8000` | 7 trang Web Console (`/fleet`, `/xai`, `/privacy`, `/incidents`, `/retrain`, `/fl`, `/benchmark`) & API |
| Flower Persistent gRPC | `:8080` | Điều phối `FedAvg` & `Federated Evaluation` |
| `client1` (`smart_home`) | `:8001` / `:9001` | Edge Read-Only UI / IoT Gateway (TCP HTTP + UDP Sensor) |
| `client2` (`smart_factory`) | `:8002` / `:9002` | Edge Read-Only UI / IoT Gateway (TCP HTTP + UDP Sensor) |
| `client3` (`smart_hospital`) | `:8003` / `:9003` | Edge Read-Only UI / IoT Gateway (TCP HTTP + UDP Sensor) |

---

## 2. Khởi chạy Hệ thống

### Bước 1: Bật PostgreSQL 16 trên Docker
Sao chép `.env.example` thành `.env` (chỉnh `DATABASE_URL` nếu bạn muốn trỏ tới container PostgreSQL sẵn có), hoặc chạy container mới:
```powershell
docker compose up -d
```

### Bước 2: Khởi chạy Cloud Server & 3 Edge Clients
```powershell
.\scripts\start_all.ps1
```
*(Tùy chọn nâng cao: chạy PowerShell với quyền Administrator trên máy đã cài Npcap kèm cờ `-EnableScapy` để bật thêm bộ giám sát L3/L4 TCP SYN cho các bài kiểm thử tầng mạng).*

### Bước 3: Chuẩn bị Đồ thị từ CSV & Phân phối tới 3 Client
```powershell
.\scripts\socctl.ps1 prepare-data --csv data/UNSW_2018_IoT_Botnet_Final_10_Best.csv --clients 3
.\scripts\socctl.ps1 distribute-data
.\scripts\socctl.ps1 clients
```

---

## 3. Bộ 13 Lệnh SOC Terminal CLI (`socctl`)

| Lệnh | Chức năng |
| :--- | :--- |
| `socctl prepare-data --csv data/UNSW_2018_IoT_Botnet_Final_10_Best.csv --clients 3` | Đọc CSV, làm sạch, chuẩn hóa riêng từng Client, tạo 3×400 đồ thị + `server_base_replay.pt`, kiểm định `fed_gat_global_model_4cls.pth`. |
| `socctl distribute-data` | Đẩy gói đồ thị xuống `client1`, `client2`, `client3`, xác minh SHA-256 & đồng bộ Base Prototypes 128 chiều. |
| `socctl benchmark-xai --samples 12` | **[M10]** Đánh giá `Fidelity+/Fidelity-/Sparsity/HitRate` trên tập Test 4 lớp & so sánh độ trễ Edge vs Cloud, cập nhật lên `/benchmark` và `/xai`. |
| `socctl clients` | Xem bảng trạng thái 3 Client (`HEALTHY` / `AFFECTED_ISOLATED`), phiên bản model và tài nguyên Gateway. |
| `socctl incidents` | Liệt kê các báo cáo sự cố chưa biết (`INC-xxx`) đã nhận từ Edge Clients. |
| `socctl inspect [INC_ID]` | Hiển thị RCA, Z-score 10 đặc trưng, kiểm toán `Subgraph-Only Privacy` và bảng đối chiếu MITRE ATT&CK. |
| `socctl label [INC_ID] --name <ClassName>` | Gán nhãn sự cố (mở rộng Global Schema `4->5->K` hoặc `--existing-class` để gộp biến thể). |
| `socctl retrain [INC_ID] --epochs 15` | Huấn luyện lại `BotnetGAT` tại Server (stream từng epoch), chạy Validation Gate, xuất `models/global_model_v{N}.pth`. |
| `socctl deploy --version <N> --only-healthy` | Targeted Rollout chỉ tới các Client `HEALTHY` (`[SKIP]` Client bị cô lập) kèm Local Federated Evaluation. |
| `socctl recover <client_id>` | Khôi phục sạch dịch vụ Gateway của Client bị nạn về `HEALTHY` và đồng bộ lên bản vá mới nhất. |
| `socctl fl-round --rounds 2` | **[Chế độ 1]** Chạy vòng Flower `FedAvg` chuẩn giữa các Client khỏe mạnh. |
| `socctl export-report --out reports` | Xuất bảng CSV & JSON từ PostgreSQL phục vụ báo cáo luận văn M10. |
| `socctl reset` | Đưa toàn bộ Server, PostgreSQL và 3 Edge Clients về Base 4-Class `v1`. |

---

## 4. Kịch bản Kiểm chứng Nghiệm thu (Lab Nội bộ)

1. **Kiểm tra trạng thái bình thường:** Truy cập `http://<HOST>:9001/iot/status`, `:9002/iot/status`, `:9003/iot/status` bằng `curl` — cả 3 đều trả `HTTP 200 OK`.
2. **Đánh giá chuẩn M10:** Chạy `.\scripts\socctl.ps1 benchmark-xai --samples 12`, kiểm tra biểu đồ độ trễ Edge vs Cloud tại `http://localhost:8000/benchmark` và Subgraph XAI 3 miền tại `http://localhost:8000/xai`.
3. **Kiểm thử phát hiện tức thì tấn công ĐÃ BIẾT ở Model `v1` (trước khi huấn luyện lại):**
   - Các mẫu quét kết nối TCP lặp nhanh / đóng-mở liên tục vào `:9001` được Gateway trích xuất về đúng phân bố lớp `Reconnaissance` gốc → Model `v1` nhận diện *In-Distribution*, kích hoạt **Surgical Active Mitigation** (`recon`) và hiển thị Subgraph XAI trên `/xai` trong khi `client1` giữ xanh `HEALTHY` (`200 OK`).
   - Khi bật thêm cờ `--enable-scapy` (Admin + Npcap), Edge Client nhận diện thêm các mẫu quét/bão gói TCP SYN tầng L3/L4 thuộc 3 lớp gốc `Reconnaissance`, `DoS`, `DDoS` ngay ở `v1` (tự động fallback an toàn nếu chưa cài Npcap).
4. **Kiểm thử sự cố chưa biết tại `client1` (`:9001`):**
   - Gateway hỗ trợ đánh giá 7 nhóm stress/bất thường trong môi trường lab cô lập:
     - Cạn Connection Pool 24 kết nối (`GET /iot/status` giữ kết nối nửa mở -> `HTTP 503 Service Unavailable`)
     - Cạn Upload Body Buffer (`POST /iot/telemetry` gửi body chậm -> `HTTP 503/408`)
     - Xác thực sai liên tiếp (`GET/POST /iot/login` -> `401` -> `HTTP 423 Locked`)
     - Tràn hàng đợi cảm biến UDP (UDP `:9001` vượt 128 gói -> `Telemetry Drop >= 35%`, `CPU >= 90%`)
     - Quét đường dẫn không tồn tại (bão `404` -> `HTTP 429 API Quota`)
     - Đầu vào dị thường tới `/iot/query` hoặc `/iot/config` (`HTTP 500 Integrity Alert`)
     - Tải HTTP L7 vượt ngưỡng (`HTTP 503 Overloaded`)
   - Khi thỏa đồng thời điều kiện kép (Sự cố tài nguyên thật **AND** `Unknown_OOD`), `client1` tự chuyển `AFFECTED_ISOLATED` (từ chối mọi phiên FL train cục bộ) và gửi báo cáo `Subgraph-Only Privacy` về Server.
5. **Phân tích, Huấn luyện lại & Tiêm phòng (Web `/retrain` hoặc CLI `socctl`):**
   - Thực hiện **Label → Retrain (`4 -> 5`) → Validation Gate PASSED → Targeted Rollout (`--only-healthy`)** đẩy bản vá chỉ xuống `client2` và `client3` (bỏ qua `client1`).
   - Nếu nhiều Client cùng gặp sự cố thuộc cùng một họ MITRE trước khi kịp vá (vd `INC-001` trên `client1` và `INC-002` trên `client2`), Server tự động **gom mẫu subgraph ẩn danh đa miền** khi Retrain và đóng đồng loạt sang `DEPLOYED` sau khi Deploy.
6. **Xác minh Phòng thủ Chủ động trên `client2` (`:9002`) & `client3` (`:9003`):**
   - Lặp lại cùng mẫu lưu lượng bất thường đó sang `:9002` và `:9003`: cả hai nhận diện *In-Distribution*, kích hoạt **Surgical Active Mitigation** bảo vệ tài nguyên giúp `curl .../iot/status` tiếp tục trả **`200 OK`** và giữ trạng thái xanh `HEALTHY`.
7. **Khôi phục `client1` & Xuất báo cáo:** Chạy `socctl recover client1` (hoặc nút Khôi phục tại `/retrain`) và `socctl export-report`.

---

## 5. Chạy Bộ Kiểm thử Tự động (`pytest`)

```powershell
python -m pytest tests/test_csv_to_graphs.py -v
python -m pytest tests/test_kali_attack_effects.py -v
python -m pytest tests/test_v1_known_scapy_and_multidomain_merge.py -v
python -m pytest tests/test_e2e_3clients_incident.py -v
```
