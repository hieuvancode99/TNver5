# 🎬 TNver5 — Kịch bản quay video demo (Federated BotnetGAT + Graph XAI + FCIL)

> Thời lượng gợi ý: **8–10 phút**. Cấu trúc 2 hồi:
> **Hồi 1** — Tấn công ĐÃ BIẾT (In-Distribution) → model phân loại đúng 4 class nền.
> **Hồi 2** — Tấn công LẠ (Out-of-Distribution) → phát hiện `Unknown_OOD` + chặn chủ động → Server gán nhãn, Client tự train (FCIL).

---

## ✅ CHECKLIST TRƯỚC KHI QUAY (quan trọng — làm 1 lần)

**Trên Windows:**
- [ ] Khởi động trọn gói bằng **PowerShell Admin** (tự bật Postgres 16, mở Firewall, bật Server + 3 Clients, đồng bộ dữ liệu):
      `.\scripts\start_all.ps1` (hoặc `socctl up`; dùng `-Restart` / `--restart` nếu đang chạy bản cũ)
- [ ] Kiểm tra Postgres: `docker ps` → thấy `tnver5_postgres ... healthy`
- [ ] Cửa sổ **client1** có dòng: `[client1] Optional Scapy L3/L4 Sniffer started on TCP port 9001 (ifaces: ...)`
      → nếu `fallback_disabled` thì thiếu Npcap/Admin, sửa trước khi quay.
- [ ] Mở trình duyệt 2 tab, phóng to:
      - `http://localhost:8000/fleet` (màn hình chính để quay)
      - `http://localhost:8000/incidents` (Incidents & RCA)
      - (phụ) `http://localhost:8000/xai` và `http://localhost:8000/privacy`

**Trên Kali:**
- [ ] `cd` tới thư mục chứa `kali_attack_scenarios.sh`
- [ ] Kiểm tra chạm đích: `curl -m3 http://172.16.1.1:9001/iot/status` → `{"status":"ok",...}`
- [ ] Phóng to font terminal cho dễ nhìn trong video.

**Bố cục màn hình quay:** nửa trái = dashboard Windows, nửa phải = terminal Kali (hoặc quay 2 màn hình).

---

## 🎬 CẢNH 0 — Giới thiệu (30s)

**Màn hình:** `localhost:8000/fleet`
**Chỉ vào:** thanh đầu — `Global Model v1`, 3 client đều `HEALTHY` (v1, 4 lớp), `0 Raw IP (0)`.

**Thuyết minh:**
> "Đây là hệ thống TNver5 — IDS dùng Federated Graph Attention Network cho 3 miền IoT: Smart Home, Smart Factory, Smart Hospital. Mô hình nền v1 biết 4 lớp: Normal, DDoS, DoS, Reconnaissance. Toàn bộ lưu lượng là thật, bắn từ máy Kali — không có nút giả lập. Lưu ý chỉ số `0 Raw IP`: server không bao giờ lưu IP thật, đảm bảo quyền riêng tư."

---

## 🎬 CẢNH 1 — Trạng thái bình thường (30s)

**Màn hình:** terminal Kali
```bash
curl -s http://172.16.1.1:9001/iot/status
```
**Kết quả:** `{"status":"ok","client_id":"client1","domain":"smart_home",...}`

**Thuyết minh:**
> "Thiết bị IoT Smart Home đang hoạt động bình thường, phản hồi 200 OK. Giờ ta bắt đầu tấn công."

---

## 🎬 HỒI 1 — TẤN CÔNG ĐÃ BIẾT (In-Distribution, qua Scapy L3/L4)

> Mỗi tấn công chạy xong **chờ ~10s** cho dashboard cập nhật & graph window flush rồi mới sang cái kế.

### CẢNH 2 — Reconnaissance (do thám) — 1 phút
**Terminal Kali:**
```bash
sudo ./kali_attack_scenarios.sh -a 1
```
**Chỉ vào dashboard:** ô class **`Reconnaissance`** sáng lên, client1 chuyển cảnh báo, Live Alert Stream có dòng phân loại `Reconnaissance` (In-Distribution, không phải OOD).

**Thuyết minh:**
> "nmap -sS quét SYN nửa mở. Scapy sniffer bắt mẫu gói ở tầng nhân, dựng đồ thị luồng, và model GAT phân loại chính xác là Reconnaissance — đây là tấn công nằm trong phân phối huấn luyện."

### CẢNH 3 — DoS (từ chối dịch vụ 1 nguồn) — 1 phút
```bash
sudo ./kali_attack_scenarios.sh -a 2
```
**Chỉ vào:** ô **`DoS`** sáng; CPU Load / Connection pool của client1 tăng.

**Thuyết minh:**
> "hping3 bắn SYN flood từ một nguồn — hàng trăm nghìn gói. Model phân loại là DoS."

### CẢNH 4 — DDoS (đa nguồn giả) — 1 phút
```bash
sudo ./kali_attack_scenarios.sh -a 3
```
**Chỉ vào:** ô **`DDoS`** sáng.

**Thuyết minh:**
> "Thêm cờ --rand-source giả hàng loạt IP nguồn. Hệ thống phân biệt được đây là DDoS đa nguồn, khác với DoS một nguồn ở cảnh trước."

**→ Chốt Hồi 1:**
> "Với 3 tấn công đã biết, mô hình Federated GAT phân loại chính xác 100% — đó là năng lực nhận diện In-Distribution."

---

## 🎬 HỒI 2 — TẤN CÔNG LẠ (Out-of-Distribution) + CHẶN CHỦ ĐỘNG

> Đây là **đóng góp chính của luận văn**: phát hiện tấn công chưa từng huấn luyện.

### CẢNH 5 — Brute force + Surgical Mitigation (điểm nhấn) — 2 phút

**Bước A — chứng minh đăng nhập hợp lệ OK.** Terminal Kali 2:
```bash
curl -s -X POST http://172.16.1.1:9001/iot/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"iot_admin","password":"TNver5_Strong!2026"}'
```
→ `{"status":"authenticated",...}`

**Bước B — tấn công.** Terminal Kali 1:
```bash
sudo ./kali_attack_scenarios.sh -a 7
```
**Chỉ vào dashboard:** Live Alert ghi **`Unknown_OOD` ~98%**, client1 đỏ "ĐANG BỊ TẤN CÔNG & CHẶN CHỦ ĐỘNG", `Auth Lock` đổi trạng thái, mục **Active Mitigation** xuất hiện IP bị chặn (đã ẩn danh).

**Bước C — chứng minh mitigation phẫu thuật.** Terminal Kali 2:
```bash
# Hành vi brute force bị chặn:
curl -s -o /dev/null -w "login = %{http_code}\n" -X POST http://172.16.1.1:9001/iot/login \
  -H 'Content-Type: application/json' -d '{"username":"admin","password":"x"}'
# NHƯNG dịch vụ chính vẫn sống:
curl -s -o /dev/null -w "status = %{http_code}\n" http://172.16.1.1:9001/iot/status
```
→ `login = 429` (chặn) nhưng `status = 200` (không sập).

**Thuyết minh:**
> "Brute force là tấn công model chưa học. Hệ thống không đoán bừa — nó gắn nhãn Unknown_OOD với độ tin cậy 98% và chặn chủ động. Quan trọng: mitigation mang tính phẫu thuật — chỉ chặn đúng hành vi tấn công, thiết bị IoT hợp lệ vẫn phục vụ bình thường, khác với kiểu chặn toàn bộ IP."

### CẢNH 6 — Chuỗi tấn công tầng ứng dụng lạ (1–2 phút)
Chạy nhanh vài loại để cho thấy độ phủ:
```bash
sudo ./kali_attack_scenarios.sh -a 5     # Slowloris -> pool 503
sudo ./kali_attack_scenarios.sh -a 10    # SQLi/CMDi injection -> 500
sudo ./kali_attack_scenarios.sh -a 9     # Endpoint fuzzing -> 429
```
**Chỉ vào:** mỗi loại sinh 1 sự kiện `Unknown_OOD` mới trong Live Alert Stream với các chỉ số khác nhau (503 / SQLi-500 / 404-429).

**Thuyết minh:**
> "Dù là Slowloris, SQL Injection hay dò endpoint — tất cả đều bị phát hiện là bất thường chưa biết và chặn, cho thấy khả năng tổng quát hoá với các họ tấn công mới."

### CẢNH 7 — Quyền riêng tư & Giải thích XAI (1 phút)
- Mở **Privacy Boundary** (`/privacy`): chỉ `0 Raw IP` — IP thật chỉ nằm trong RAM của Edge, server chỉ nhận đồ thị ẩn danh.
- Mở **Multi-Domain XAI** (`/xai`): chỉ vào subgraph quan trọng + top source → "model giải thích được vì sao nó cảnh báo".

**Thuyết minh:**
> "Hệ thống minh bạch: XAI chỉ ra chính xác luồng và nút gây nghi ngờ; đồng thời đảm bảo riêng tư — không IP thật nào rời khỏi Edge."

---

## 🎬 CẢNH 8 (TÙY CHỌN) — Vòng đời FCIL: học lớp mới (1–2 phút)
- ⚠️ Dừng hẳn lệnh tấn công trước khi gán nhãn. Nếu gateway của Client bị tấn công vẫn đang chịu tải (pool, CPU, 401/404/injection trong 5 giây gần nhất), Client đó từ chối train và Cloud báo lỗi *"vẫn đang chịu tải tấn công… hãy chờ tấn công lắng xuống rồi gán nhãn lại"*. Chờ vài giây rồi gán nhãn lại là được.
- Mở **Incidents & RCA** (`/incidents`): cho thấy các sự cố `Unknown_OOD` đã gom nhóm.
- Mở **Sự cố & Gán nhãn** (`/retrain`): chọn sự cố → xem RCA, Z-score, Subgraph XAI, MITRE → gán nhãn (vd `Slowloris`) và bấm **Gán nhãn & gửi trọng số mới cho Client**.
  - Hoặc trên terminal: `.\scripts\socctl.ps1 label INC-001 --name Slowloris --mitigation-family slowloris` (terminal hiện từng vòng FL, Gate, kết quả cập nhật).
- Mở Edge UI `:8002` / `:8003`: thẻ **Huấn luyện cục bộ & Bảng hội tụ** hiện loss / độ chính xác theo từng epoch khi Client tự train; sau khi Gate PASSED, Client tự cập nhật lên `v2` (Client đang cô lập bị bỏ qua).

**Thuyết minh:**
> "Server chỉ tìm hiểu sự cố và gán nhãn, không tự train. Khi có trọng số mới, chính các Client tự train cục bộ, Server gộp và kiểm tra bằng Validation Gate, rồi tự cập nhật phiên bản mới nhất cho các Client khỏe — model học thêm lớp mới mà không quên lớp cũ."

---

## 🎬 CẢNH 9 — Kết (30s)
**Màn hình:** quay lại `/fleet`.
**Thuyết minh:**
> "TNver5 kết hợp Federated GAT, phát hiện OOD, chặn chủ động phẫu thuật, XAI và học lớp tăng dần — một IDS cho IoT vừa chính xác, vừa minh bạch, vừa bảo mật dữ liệu. Xin cảm ơn."

---

## 📋 BẢNG LỆNH NHANH (dán khi quay)

| Cảnh | Lệnh | Kết quả mong đợi |
|------|------|------------------|
| 1 | `curl -s http://172.16.1.1:9001/iot/status` | 200 ok |
| 2 | `sudo ./kali_attack_scenarios.sh -a 1` | class **Reconnaissance** |
| 3 | `sudo ./kali_attack_scenarios.sh -a 2` | class **DoS** |
| 4 | `sudo ./kali_attack_scenarios.sh -a 3` | class **DDoS** |
| 5 | `sudo ./kali_attack_scenarios.sh -a 7` | **Unknown_OOD** + 429/200 |
| 6 | `-a 5` / `-a 10` / `-a 9` | 3 sự kiện OOD khác nhau |

Đổi `-p 9002` hoặc `-p 9003` để demo trên Smart Factory / Smart Hospital.

---

## 🧯 XỬ LÝ SỰ CỐ KHI QUAY

| Hiện tượng | Nguyên nhân | Khắc phục |
|-----------|-------------|-----------|
| `-a 1/2/3` không hiện gì | Scapy chưa bật (SYN half-open vô hình với user-space) | Khởi động lại bằng PowerShell **Admin**, xác nhận log "Sniffer started" |
| `fallback_disabled` ở log client1 | Thiếu Npcap hoặc không chạy Admin | Cài Npcap (WinPcap mode) + chạy Admin |
| Preflight không 200 OK | Firewall / client chưa chạy | `.\scripts\start_all.ps1 -Restart` (tự mở firewall & khởi động lại) |
| Dashboard không cập nhật | Postgres tắt | Bật Docker Desktop rồi chạy `.\scripts\start_all.ps1 -Restart` (hoặc `socctl up --restart`) |
| Class hiện chồng lên nhau | Chạy quá nhanh | Chờ ~10s giữa các tấn công, hoặc bấm reset trên Edge UI |
