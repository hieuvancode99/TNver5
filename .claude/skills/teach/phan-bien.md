# Những chỗ hội đồng có thể đào

Mỗi mục gồm: sự thật đã kiểm tra trong repo (ngày 2026-12-18), vì sao bị hỏi, và hướng trả lời.
Kiểm tra lại code trước khi dạy, vì nhóm có thể đã sửa. Đừng đưa hướng trả lời ra trước khi người
học tự thử.

## A. Dữ liệu và đánh giá

**A1. Chỉ có 477 luồng Normal.**
`dataset_manifest.json` ghi Normal = 477, mỗi lớp tấn công 30.000. Chia 3 client rồi tách 75/25 thì
mỗi client còn 119 luồng Normal để train và 40 để test. Từ 40 luồng đó sinh ra 26 đồ thị Normal test,
mỗi đồ thị 35–50 luồng, nên các đồ thị gần như trùng nhau, chỉ khác nhiễu. Nền của đồ thị tấn công
cũng lấy từ 40 luồng này.
*Hướng trả lời:* Thừa nhận; đây là đặc điểm của tập Bot-IoT. 240 đồ thị test không phải 240 mẫu độc
lập, nên độ chính xác thật kém chắc chắn hơn con số gợi ý. Khắc phục: thêm luồng Normal từ tập đầy đủ
hoặc tập khác, đánh giá chéo nhiều seed, báo cáo khoảng tin cậy.

**A2. "Kiểm định độc lập" 93,75% có thật sự độc lập?**
Báo cáo mục 4.6 nói đã khắc phục việc chọn checkpoint trên tập test bằng cách kiểm định lại trên phân
hoạch mới. Nhưng `csv_to_graphs.py` dùng cùng seed 42, cùng cách chia `seq`, cùng tỷ lệ 75/25 như
`Doan.ipynb` Cell 3. Các luồng test về cơ bản là cùng một tập; khác chủ yếu ở cách lấy mẫu cửa sổ và nhiễu.
*Hướng trả lời:* Không gọi là "độc lập". Nói đúng: đây là kiểm tra khả năng tái lập của pipeline.
Khắc phục: tách tập validation riêng để chọn checkpoint, giữ test chỉ dùng một lần.

**A3. Cổng kiểm định chọn epoch trên chính tập nó dùng để chấm.**
`retrain_for_incident` chọn epoch tốt nhất theo tập val rồi dùng luôn điểm đó để quyết định qua cổng.
Phần val 4 lớp gốc lại lấy từ đồ thị test của các client (`server_base_replay.pt`).
*Hướng trả lời:* Điểm qua cổng hơi lạc quan. Cổng vẫn có ích để chặn bản hỏng, nhưng không phải ước
lượng khách quan. Khắc phục: thêm tập giữ riêng chỉ chấm một lần.

**A4. Lớp mới 95–100% đo trên cái gì?**
20 đồ thị val của lớp mới được khâu từ vài mảnh của *cùng một* sự cố; nếu dưới 4 mảnh thì train và val
dùng chung mảnh. Con số cho thấy mô hình nhớ được sự cố này, chưa chứng minh nhận ra biến thể khác.
*Hướng trả lời:* Bằng chứng mạnh hơn là thử tấn công lại trên client2 và client3 (mục 4.4.2, 4.4.3).
Nhưng đó vẫn là cùng công cụ, cùng tham số. Bước tiếp theo: đổi tốc độ, số kết nối, công cụ.

## B. Phương pháp

**B1. Vì sao FL hơn Local tới 10 điểm?**
Local chỉ học dữ liệu của một client (35 epoch), còn FL dùng dữ liệu cả ba (25 vòng × 2 epoch). So sánh
này cho thấy lợi ích của nhiều dữ liệu hơn, chưa tách riêng đóng góp của FL. Tỷ lệ nhãn cũng cân bằng
giữa ba miền.
*Hướng trả lời:* FL đạt điều đó mà không gom dữ liệu. Khắc phục: thêm mốc huấn luyện tập trung và
thử lệch nhãn kiểu Dirichlet.

**B2. Đặc trưng của tấn công lạ do Gateway gán, không phải đo thuần. Đây là câu khó nhất.**
Các hàm `_emit_*_flow` trong `iot_gateway.py` tự đặt `state_number` (Slowloris = 8, BruteForce = 7...)
và đặt hoặc kẹp nhiều giá trị khác, ví dụ thời lượng = thời gian giữ × 4. Hồ sơ MITRE trong
`incident_analyzer.py` dùng đúng các hằng số đó. Vì vậy OOD tách biệt rõ và điểm khớp MITRE ~97% một
phần là do thiết kế. Phần hạn chế của báo cáo chưa nêu điều này.
*Hướng trả lời:* Tự nêu trước khi bị hỏi. Gateway đóng vai bộ trích đặc trưng tầng ứng dụng: nó thấy
ngữ cảnh HTTP mà NetFlow không có, rồi mã hóa vào trường trạng thái. Thực nghiệm chứng minh vòng khép
kín phát hiện → học lại → phòng thủ chạy được, chưa chứng minh khả năng phát hiện zero-day bất kỳ.
Khắc phục: bỏ mã trạng thái riêng rồi đo lại (ablation), đo đặc trưng bằng Zeek hoặc Argus.

**B3. Hybrid_Rollout là giải thích mô hình hay chỉ là luật khoảng cách?**
65% điểm đến từ khoảng cách tới đường cơ sở Normal, không đi qua mô hình.
*Hướng trả lời:* Vì thế mới đặt tên Hybrid và có bản Pure để đối chứng. Với tấn công lạ, mô hình chưa
có logit lớp đó nên khó giải thích thuần mô hình; cái cần là khoanh vùng cạnh bất thường.

**B4. Edge AUC tính bằng đâu?**
Báo cáo nêu Edge AUC (0,7668 cho Edge_GradXInput) nhưng không có đoạn code nào trong repo tính chỉ số
này; lệnh `benchmark-xai` hiện không xuất ra nó.
*Hướng trả lời:* Phải tìm lại hoặc viết lại script tính trước ngày bảo vệ. Nếu không tái lập được thì
không nên dựa vào con số đó.

**B5. Trễ Cloud 27–28 ms đến từ đâu?**
README và Bảng 4.5 mô tả mạng WAN *mô phỏng* (14 ms + 10 Mbps). Từ commit `b98e989`, code đã bỏ công
thức đó và đo vòng HTTP thật. Chạy lại trên một máy sẽ là loopback, nên trễ mạng nhiều khả năng thấp
hơn và tỷ lệ "nhanh gấp 5,33–5,91 lần" có thể không còn đúng.
*Hướng trả lời:* Chọn một cách và thống nhất báo cáo với code. Tốt nhất: chạy Edge và Cloud trên hai
máy rồi cập nhật số liệu. Tính toán thuần ở Edge và Cloud gần bằng nhau (5,24 so với 4,61 ms), nên
toàn bộ lợi thế tốc độ của Edge nằm ở chi phí mạng.

**B6. Vì sao 16 luồng lại chậm hơn 1 luồng?**
GNNExplainer: 833,77 ms với 1 luồng, 1.643,75 ms với 16 luồng (Bảng 4.5).
*Hướng trả lời:* Đồ thị chỉ ~40 cạnh, mỗi phép tính quá nhỏ nên chi phí chia việc và đồng bộ luồng lớn
hơn phần tiết kiệm được. GPU hoặc gom nhiều đồ thị thành lô thì kết luận có thể đảo ngược.

## C. Quyền riêng tư và an ninh

**C1. Dữ liệu đã nằm ở server thì FL bảo vệ gì?**
`prepare-data` chạy trên server, tạo đồ thị cho cả ba client rồi mới phát xuống. `server_base_replay.pt`
cũng trích từ đồ thị của client.
*Hướng trả lời:* Đó là bước dựng thí nghiệm, vì chỉ có một tập dữ liệu công khai. Cam kết riêng tư áp
dụng cho lưu lượng thật lúc vận hành. Không nói "dữ liệu chưa bao giờ rời Edge" cho cả đồ án.

**C2. Đã đạt Differential Privacy chưa?**
Chưa. Không cắt ngưỡng độ nhạy, không tính ngân sách (ε, δ). "0 IP thô" chỉ nghĩa là không còn chuỗi
IPv4; cấu trúc đồ thị và đặc trưng vẫn có thể lộ thông tin.
*Hướng trả lời:* Gọi là nhiễu lấy cảm hứng từ DP. Khắc phục: cắt chuẩn L2, dùng cơ chế Gauss có kế toán
ngân sách.

**C3. Client độc hại gửi trọng số xấu thì sao?**
Cô lập chỉ chặn client đã tự phát hiện bị nạn. FedAvg không chống được client cố ý đầu độc. Kênh Flower
không có mTLS.
*Hướng trả lời:* Nằm ngoài mô hình đe dọa hiện tại. Khắc phục: Krum hoặc trimmed mean, mTLS, Secure
Aggregation.

**C4. Chặn theo IP thì kẻ giả mạo IP qua mặt được không?**
Với tấn công cần hoàn tất kết nối TCP (Slowloris, dò mật khẩu) thì khó giả IP. Với UDP hoặc SYN giả
nguồn thì được, và còn có thể khiến chặn nhầm người vô can.
*Hướng trả lời:* Nêu rõ ranh giới này. Khắc phục: SYN cookies, lọc nguồn ở router, giới hạn tốc độ theo
dịch vụ.

## D. Độ khớp giữa báo cáo và code

**D1. Số ca kiểm thử.** Báo cáo và README ghi 13. Thư mục `tests/` hiện có 16, do thêm 3 ca trong
`test_scapy_port_sweep.py`. Báo cáo ghi ca end-to-end `FAILED`; cần chạy lại để biết trạng thái hiện tại.

**D2. "Bảy" nhóm sự cố.** `detect_gateway_impact` có 8 nhánh đánh số; nhánh 8 là CPU cao kéo dài, dùng
chung nhãn `RESOURCE_SATURATION` với UDP.

**D3. Thay mô hình "dưới 1 ms".** Docstring nói dưới 1 ms, báo cáo ghi 16–24 ms. Đường Flower chỉ đo lúc
đổi con trỏ; đường WebSocket/HTTP đo cả nạp tệp checkpoint. Hai con số đo hai việc khác nhau.
