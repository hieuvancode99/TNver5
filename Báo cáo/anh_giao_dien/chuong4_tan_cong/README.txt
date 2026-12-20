Anh chup giao dien TNver5 trong lan chay thuc (17/12/2026, localhost, Windows 11), dung cho Chuong 4.
Kich ban: tan cong CHUA BIET (Slowloris, mo hinh v1) vao client1 :9001 -> INC-001 -> gan nhan, retrain v2
-> trien khai only-healthy (client2, client3) -> tan cong lai client2/client3 = tan cong DA BIET voi v2 (bi chan, van HTTP 200)
-> khoi phuc client1 -> 1 vong Flower FedAvg tao v3.
Luu luong tan cong sinh bang script Python tren chinh may (nguon 127.0.0.1), khong phai tu Kali.

c1_*  : kich ban tan cong chua biet (Slowloris, client1)
c2_*  : kich ban tan cong da biet (client2 sau khi co v2)
goc/  : anh nguyen kich thuoc chua cat
  s2_fleet, s2_incidents, s2_privacy, s2_xai, s2_edge_client1 : ngay khi INC-001 xay ra
  s2_retrain_labeled, s2_retrain_done                         : sau gan nhan / sau retrain v2 (duong dan checkpoint da lam mo)
  s2_fl, s2_fleet_after_deploy                                : sau khi trien khai v2 (client1 SKIP)
  s2_edge_client2_mitigated, s2_fleet_mitigated               : client2, client3 chan Slowloris bang v2
  s2_fleet_recovered, s2_edge_client1_recovered               : sau khi khoi phuc client1
  s3_fl, s3_benchmark                                         : sau vong FedAvg (v3)
Chua co anh BruteForce (INC-002) va tan cong da biet thuoc 4 lop goc (DDoS/DoS/Recon) bang luu luong song.

benchmark_xai/ : sau khi chay socctl benchmark-xai (9 mau/mien, GNNExplainer 60 epoch), TRUOC khi tan cong.
  s1_xai, s1_benchmark : do thi con XAI + bang Fidelity/Sparsity/HitRate/do tre Edge-Cloud (localhost: Cloud chua nhanh hon Edge)
  s1_edge_client1..3   : khung XAI cua Edge hien ket qua benchmark (do thi kiem thu tu UNSW Bot-IoT, khong phai luu luong song)
