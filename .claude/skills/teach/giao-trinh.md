# Giáo trình 12 bài

Đi theo đường của dữ liệu: gói tin → đồ thị → mô hình → quyết định → giải thích → máy chủ →
mô hình mới. Đã đối chiếu với code ngày 2026-12-18. Tên hàm ổn định hơn số dòng, nên hãy tìm
theo tên hàm.

Nếu gần ngày bảo vệ, học theo thứ tự: 1, 3, 4, 5, 8, 10, rồi các bài còn lại.

## Bài 1. Bức tranh toàn cảnh
- **Đích:** kể được hành trình của một cuộc tấn công Slowloris vào nhà thông minh, từ gói tin
  đầu tiên đến lúc hai miền kia miễn nhiễm, không cần nhìn tài liệu.
- **Đọc:** `README.md` mục 4; `edge_client/defense_worker.py` hàm `_process_graph`.
- **Ý chính:** `_process_graph` có 3 nhánh. Lạ (OOD) thì ghi nhận, không tự chặn. Tấn công đã
  biết thì chặn phẫu thuật. Bình thường thì bỏ qua. Cả hệ thống xoay quanh 3 nhánh này.
- **Câu hỏi kiểm tra:** Vì sao gặp tấn công lạ lại không chặn ngay?

## Bài 2. Mạng IoT và bảy kiểu tấn công
- **Đích:** với mỗi kiểu, nói được nó làm cạn tài nguyên nào và dấu hiệu nhìn thấy ở Gateway.
- **Đọc:** `shared/config.py` (nhóm `GATEWAY_*`, `TRIGGER_*`); `detect_gateway_impact` trong
  `edge_client/health_monitor.py`; `scripts/kali_attack_scenarios.sh`.
- **Ý chính:** Gateway có giới hạn thật: 24 kết nối, 16 khe body, hàng đợi 128 gói UDP.
  Slowloris chiếm chỗ chứ không cần băng thông. Tầng ứng dụng không thấy quét SYN vì kết nối
  chưa hoàn tất bắt tay, nên mới cần Scapy.
- **Câu hỏi kiểm tra:** 26 kết nối là rất ít. Vì sao đủ làm sập dịch vụ?

## Bài 3. Từ luồng mạng thành đồ thị
- **Đích:** vẽ tay một cửa sổ 5 luồng thành đồ thị, điền được 4 đặc trưng nút.
- **Đọc:** `create_graph_from_window` và `prepare_data_pipeline` trong
  `data_pipeline/csv_to_graphs.py`; `build_graph` trong `shared/flow_extractor.py`.
- **Ý chính:** Nút là địa chỉ IP, cạnh là luồng, nhiều cạnh song song được phép. 4 đặc trưng nút:
  tỷ lệ gửi, tỷ lệ nhận, srate trung bình khi gửi, drate trung bình khi nhận. 10 đặc trưng cạnh
  nằm trong `EDGE_FEATURE_COLS`. Mỗi cửa sổ 35–50 cạnh, mang một nhãn cho cả đồ thị.
  Scaler chỉ khớp trên tập train của từng client.
- **Dễ nhầm:** chỉ luồng tấn công được chia theo `seq`; luồng Normal được xáo rồi chia đều.
- **Thực hành:** nạp `data/staged_graphs/client_1_graphs.pt` (`weights_only=False`), in một đồ thị,
  đối chiếu từng kích thước tensor.
- **Bẫy:** phan-bien A1, A2.

## Bài 4. BotnetGAT
- **Đích:** theo dõi kích thước tensor qua từng tầng và nói mỗi tầng để làm gì.
- **Đọc:** lớp `BotnetGAT` trong `shared/gat_model.py`.
- **Ý chính:** Nút 4→64 và trung bình cạnh 10→64, ghép thành 128. `gat1` có 4 head cho 256,
  `gat2` về 64. Mean pool ghép max pool cho 128, rồi classifier 128→64→K. Tổng 28 tensor,
  113.092 tham số ở 4 lớp.
- **Hiểu sâu:** GAT gốc xếp hạng hàng xóm giống nhau cho mọi nút truy vấn (chú ý tĩnh). GATv2 đổi
  thứ tự phép tuyến tính và LeakyReLU nên xếp hạng phụ thuộc nút đang xét (chú ý động).
  Mean pool nắm bức tranh chung, max pool giữ được một đột biến nhỏ mà mean sẽ làm loãng.
- **Câu hỏi kiểm tra:** Có 3 luồng tấn công giữa 45 luồng nền. Pooling nào còn nhìn thấy chúng?

## Bài 5. Học liên kết
- **Đích:** tính tay FedAvg với 3 client; giải thích hai chế độ của Flower.
- **Đọc:** `server/fl_strategy.py` (`DualModeStrategy`, `run_fedavg_rounds`,
  `push_rollout_via_flower`); `EdgeFlowerClient` trong `edge_client/fl_worker.py`.
- **Ý chính:** FedAvg lấy trung bình trọng số theo số mẫu. Chế độ 1 huấn luyện: gọi `fit` rồi gộp.
  Chế độ 2 phát hành: không huấn luyện, dùng `evaluate` với `apply_update=True` để đẩy mô hình và
  chấm điểm tại chỗ. Máy đang bị cô lập bị loại ở hai nơi: server không chọn, và `fit` tự từ chối.
- **Câu hỏi kiểm tra:** Vì sao mượn `evaluate` để phát hành thay vì viết kênh riêng?
- **Bẫy:** phan-bien B1, C1.

## Bài 6. Phát hiện tấn công lạ (OOD)
- **Đích:** giải thích vì sao softmax 99% vẫn có thể sai hoàn toàn, và đồ án xử lý thế nào.
- **Đọc:** `shared/ood_engine.py`, nhất là `_graph_behavior_vector`, `fit_from_graphs`, `score_graph`.
- **Ý chính:** Mỗi lớp có một nguyên mẫu và bán kính ở hai không gian: 128 chiều (khoảng cách cosin)
  và 10 chiều hành vi (khoảng cách L2). Thêm năng lượng và entropy để đo độ phân vân. Có 4 lý do bị
  coi là lạ: hành vi vượt 1,18 lần bán kính; vượt cả hai không gian; hoặc vượt một không gian kèm
  độ phân vân cao (hai trường hợp). Bán kính là phân vị 97% nhân biên, có sàn và trần.
- **Dễ bỏ sót:** lớp mới học (id ≥ 4) có ngoại lệ, được tin khi độ tự tin ≥ 0,55 và hành vi nằm trong
  1,25 lần bán kính.
- **Bẫy:** phan-bien B2.

## Bài 7. Điều kiện kép và chặn phẫu thuật
- **Đích:** vẽ máy trạng thái HEALTHY ↔ AFFECTED_ISOLATED và chuyện gì xảy ra ở mỗi mũi tên.
- **Đọc:** `evaluate_dual_condition` trong `edge_client/health_monitor.py`; `add_mitigation` và
  `infer_mitigation_family` trong `edge_client/iot_gateway.py`; `edge_client/model_store.py`.
- **Ý chính:** Chỉ cô lập khi đồ thị lạ trong 15 giây gần nhất VÀ dịch vụ suy giảm thật. Chặn phẫu
  thuật theo từng họ tấn công, nên dịch vụ chính vẫn trả 200. Mô hình được thay bằng cách dựng bản
  mới bên ngoài rồi đổi con trỏ, nên luồng suy luận không phải chờ.
- **Câu hỏi kiểm tra:** Nếu chỉ dùng điều kiện OOD, hệ thống sẽ phiền phức ra sao khi vận hành thật?

## Bài 8. Giải thích đồ thị (XAI)
- **Đích:** nói được mỗi phương pháp trả lời câu hỏi gì, và đọc được Bảng 4.5.
- **Đọc:** `shared/xai_engine.py`.
- **Ý chính:**
  - `Pure_Attention_Rollout`: nhân ma trận chú ý qua các tầng. Chỉ để đối chứng. Softmax chia nhỏ
    trọng số khi nhiều cạnh song song cùng đổ về một nút.
  - `Hybrid_Rollout`: 35% chú ý + 65% khoảng cách tới đường cơ sở Normal. Có heuristic. Giải thích
    live cho cả tấn công đã biết lẫn OOD (nhanh, ~4 ms).
  - `Dual-Objective GNNExplainer`: học mặt nạ cạnh qua nhiều bước, tối ưu cả đủ lẫn cần. Chậm
    (~1,5 s/đồ thị) nên chỉ dùng cho báo cáo sự cố (trộn với Hybrid_Rollout) và benchmark.
  - Dự án chỉ dùng 2 họ này. `Edge_GradXInput` (đạo hàm × đầu vào) đã bỏ: trên cửa sổ live nó gần
    như không chấm điểm vào kẻ tấn công.
- **Chỉ số:** Fidelity+ = P(G) − P(bỏ phần quan trọng), cao là tốt (phần đó *cần*). Fidelity− =
  P(G) − P(chỉ giữ phần quan trọng), gần 0 là tốt (phần đó *đủ*).
- **Thực hành:** tính cả hai chỉ số bằng tay với P(G)=0,95; P(bỏ)=0,15; P(giữ)=0,93.
- **Bẫy:** phan-bien B3, B4, B5.

## Bài 9. Quyền riêng tư đồ thị con
- **Đích:** liệt kê chính xác cái gì rời khỏi Edge và cái gì không.
- **Đọc:** `SubgraphAnonymizer` trong `shared/anonymizer.py`; `extract_important_subgraph`;
  `ingest_incident_report` trong `server/state.py` (nơi quét lại IP thô).
- **Ý chính:** Ba lớp: cắt bỏ cạnh không quan trọng, HMAC-SHA256 với muối 32 byte giữ tại Edge,
  cộng nhiễu Gauss. HMAC khác băm thường ở chỗ không có muối thì không thể thử hết 2^32 địa chỉ IPv4.
- **Câu hỏi kiểm tra:** Băm SHA-256 thuần có che được địa chỉ IPv4 không? Vì sao?
- **Bẫy:** phan-bien C1, C2.

## Bài 10. Học lớp mới mà không quên (FCIL)
- **Đích:** giải thích quên thảm họa và từng cơ chế chống quên góp phần gì.
- **Đọc:** `expand_classes` trong `shared/gat_model.py`; `_stitch_attack_subgraph_with_normal_bg` và
  `retrain_for_incident` trong `server/retrainer.py`.
- **Ý chính:** Thêm hàng mới vào lớp cuối, giữ nguyên hàng cũ. Edge chỉ gửi mảnh tấn công, nên server
  khâu nó với nền Normal có sẵn. Hàm mất mát: `CE + 2,2·KD + 0,5·neo trọng số`, nhiệt độ KD = 2.
  Ba tốc độ học: đầu ra 3e-3, lớp chiếu 7,5e-4, thân 4,5e-5. Cổng kiểm định: 4 lớp gốc ≥ 95%,
  lớp mới ≥ 90%.
- **Tính tay:** tập kiểm định có 96 đồ thị gốc và 20 đồ thị lớp mới. Vậy 95% lớp mới nghĩa là sai
  đúng 1 đồ thị; trượt ngưỡng gốc nghĩa là sai từ 5 đồ thị.
- **Bẫy:** phan-bien A3, A4.

## Bài 11. Máy chủ, cơ sở dữ liệu và phân tích sự cố
- **Đích:** lần theo một sự cố từ `POST /api/incidents/report` đến khi đóng.
- **Đọc:** `server/incident_analyzer.py`; `server/db_models.py` (10 bảng); `label_incident`,
  `retrain_incident`, `deploy_model` trong `server/state.py`.
- **Ý chính:** Z-score cho biết đặc trưng nào lệch khỏi Normal. Điểm khớp MITRE = 0,6 × giống đặc
  trưng + 0,4 × giống triệu chứng. Con người gán nhãn, máy chỉ gợi ý. Sự cố cùng họ từ nhiều miền
  được gộp trước khi huấn luyện lại. Phát hành qua Flower, máy nào không tới được thì đi đường WebSocket.
- **Câu hỏi kiểm tra:** Vì sao bước gán nhãn vẫn cần con người?
- **Bẫy:** phan-bien B2.

## Bài 12. Đọc kết quả và tổng duyệt
- **Đích:** với mỗi con số chính trong Chương 4, nói được cách đo, tập dữ liệu và giới hạn.
- **Đọc:** Chương 4 của `Báo cáo/BCBV_M10_TNver5.md`; `data/staged_graphs/dataset_manifest.json`;
  thư mục `tests/`.
- **Cách học:** người học tự giải thích từng bảng, bạn phản biện. Kết thúc bằng một lượt `hoi-dong`.
- **Bẫy:** toàn bộ phan-bien.
