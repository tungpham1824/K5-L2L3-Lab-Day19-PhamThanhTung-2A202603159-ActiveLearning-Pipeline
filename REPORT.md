# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số tiền huấn luyện COCO, dùng thống nhất cho baseline và cả 3 vòng `round0`, `round1`, `round2`; cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):** 30 ảnh test đã chốt (`test_sha256`: `a821b03f460b20abb1fb7d9b3ed00c5b996677095e7b71427fe3bb49e978c871`), tổng 84 box: `car` = 68, `truck` = 7, `pedestrian` = 9.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 42` để lấy mẫu 20 ảnh từ `data/pool/images/` trải đều qua các đoạn ghi và đảm bảo khoảng cách thời gian giữa hai ảnh cùng đoạn ghi tối thiểu 3 giây. Cách chọn này giúp tập train khởi đầu (`round0`: 40 box gồm 29 `car`, 5 `truck`, 6 `pedestrian`) bao phủ nhiều bối cảnh ánh sáng và góc đường khác nhau thay vì tập trung vào một đoạn ghi liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ chặt [docs/GUIDELINE.md](docs/GUIDELINE.md) cho cả bộ test và 3 vòng train: chỉ gán vật có chiều cao $\ge 16\text{ px}$ trên ảnh gốc 480×300 (kiểm tra và xóa box cao dưới 16 px, ví dụ đã rà và bỏ box nhỏ dưới ngưỡng trên `d19_253.jpg`), bỏ hẳn xe buýt, rơ-moóc, ảnh phản chiếu và nắp capo xe ghi hình; với xe đỗ xa bị hòa thành khối mờ thì bỏ qua để giữ nhất quán giữa test và train.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.660 | 0.724 | 0.845 | 0.780 | 0.846 | 0.364 | 0.769 |
| round0 | 20 | 0.683 | 0.791 | 0.810 | 0.800 | 0.894 | 0.586 | 0.570 |
| round1 | 35 | 0.693 | 0.813 | 0.881 | 0.846 | 0.939 | 0.513 | 0.627 |
| round2 | 50 | 0.781 | 0.796 | 0.881 | 0.836 | 0.930 | 0.700 | 0.713 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 45 / 7 / 2 / 7 / 6 | `d19_238.jpg` (độ bất định 0,9400; 8 box ở ngưỡng 0,05): khung hình có cả `car` và `pedestrian`, gồm xe nhỏ ở xa (~18 px) và box gần chưa sát mép nên nhiều dự đoán rơi quanh độ tin cậy 0,5; cần chỉnh lại 2 box (`pedestrian` và `car`). |
| round2 | 15 / 15 | 37 / 1 / 1 / 3 / 4 | `d19_088.jpg` (độ bất định 0,6960; 6 box ở ngưỡng 0,05): nhiều xe ở xa sát ngưỡng 16 px (cao 16,7–22,4 px) và 1 `pedestrian` nhỏ (~19 px) bị pre-label bỏ sót, khiến model phân vân ở vùng vật nhỏ/xa. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với baseline (`mAP50 = 0,660`, `Precision = 0,724`, `Recall = 0,845`, `F1 = 0,780`), model sau vòng cuối `round2` (50 ảnh train) tăng mạnh lên `mAP50 = 0,781` (+0,121), `Precision = 0,796` (+0,072), `Recall = 0,881` (+0,036) và `F1 = 0,836` (+0,056). Xét theo từng lớp từ baseline đến `round2`: `car` tăng từ `0,846` lên `0,930` (+0,084), `truck` tăng từ `0,364` lên `0,700` (+0,336), còn `pedestrian` giảm mạnh ở `round0` (`0,769` → `0,570`) rồi phục hồi dần qua `round1` (`0,627`) và `round2` (`0,713`, vẫn thấp hơn baseline 0,056).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - **Cải thiện nhiều nhất:** `truck` (+0,336 AP50, từ `0,364` lên `0,700`, đồng thời Precision đạt `1,000` ở `round2` với 0 FP). Nguyên nhân là định nghĩa `truck` theo guideline của bài khác với COCO (không tính xe buýt, rơ-moóc, pickup thùng thấp tính là `car`); ở baseline có tới 10 FP `truck`, nên khi fine-tune đúng quy ước bài lab, model giảm hẳn nhận nhầm và tăng mạnh AP50.
  - **Kém nhất (ở `round2`):** `truck` (`AP50 = 0,700`, `Recall = 0,429`, chỉ phát hiện đúng 3/7 box GT) và `pedestrian` (`AP50 = 0,713`, `Recall = 0,667`, vẫn chưa vượt baseline `0,769`). Nguyên nhân chính là mất cân bằng dữ liệu rất lớn: trong tổng 50 ảnh train có 115 box `car` nhưng chỉ có 13 box `truck` và 15 box `pedestrian`, nên đầu phát hiện dễ quên đặc trưng COCO của `pedestrian` ở vòng đầu và vẫn thiếu mẫu đa dạng cho hai lớp hiếm.
- **Lỗi theo ID ảnh (tại `round2`, ngưỡng `conf >= 0,25`, `IoU >= 0,5`):**
  - **Ví dụ bỏ sót (FN):** `d19_035.jpg` (bỏ sót 1 `car` cao 16,0 px) và `d19_266.jpg` (bỏ sót 2 `pedestrian` cao 30 px và 46 px). *Giả thuyết:* `d19_035.jpg` có xe nằm đúng ngưỡng tối thiểu 16 px nên đặc trưng rất mờ sau khi trích xuất; với `d19_266.jpg`, số mẫu `pedestrian` trong tập train còn ít (15 box) khiến model khó phát hiện người ở tư thế/ánh sáng khác hoặc bị che một phần.
  - **Ví dụ nhận nhầm (FP):** `d19_272.jpg` (nhận nhầm 1 `truck` cao 42 px thành `car` với `conf = 0,78`, `IoU = 0,95` so với box GT `truck`; tương tự trên `d19_070.jpg` với `conf = 0,26`, `IoU = 0,93`). *Giả thuyết:* số mẫu `car` áp đảo (`115` vs `13` `truck`) khiến model có thiên kiến gán nhãn `car` cho xe tải nhỏ/van thân kín ở góc chụp nghiêng.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** Ảnh vòng 0 được lấy mẫu đều theo đoạn ghi có mật độ vật trung bình thấp (**2,00 box/ảnh**, tổng 40 box trên 20 ảnh). Ngược lại, ảnh model chọn theo độ bất định ở vòng 1 và vòng 2 có mật độ vật cao hơn rõ rệt (**4,07 box/ảnh** ở `round1` với 61 box/15 ảnh và **2,80 box/ảnh** ở `round2` với 42 box/15 ảnh), tập trung vào các khung hình đông xe, có vật nhỏ sát ngưỡng 16 px hoặc pha trộn nhiều lớp. Ngoài ra, chất lượng pre-label cải thiện rõ từ `round1` sang `round2`: số box cần sửa giảm từ 22 thao tác (`7 chỉnh, 2 đổi lớp, 7 thêm, 6 xóa`) xuống còn 9 thao tác (`1 chỉnh, 1 đổi lớp, 3 thêm, 4 xóa`).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Số lượng ảnh test nhỏ và chỉ đến từ 3 đoạn ghi nên phương sai đánh giá rất cao, đặc biệt với lớp hiếm (`truck` chỉ có 7 box, `pedestrian` chỉ có 9 box): chỉ cần thay đổi 1–2 dự đoán đúng/sai đã làm AP50 dao động hàng chục phần trăm (như `truck` giảm ở `round1` rồi nhảy vọt ở `round2`). Do đó, kết quả chỉ phản ánh tốt trên phân phối gần 3 đoạn ghi này, chưa đủ khẳng định khả năng tổng quát hóa sang điều kiện thời tiết, ban đêm hoặc khu vực giao thông khác.
- **Vòng dừng và hướng làm tiếp nếu có thêm hai giờ:** Tôi dừng ở `round2` (đủ 50 ảnh train theo quy trình chuẩn và đạt `mAP50 = 0,781`, tăng đều qua cả 3 vòng). Nếu có thêm hai giờ, tôi sẽ: (1) chạy thêm `round3` (từ `selections/round3.txt`) và ưu tiên rà kỹ các khung hình có `truck` và `pedestrian` để khắc phục mất cân bằng lớp; (2) mở rộng bộ test độc lập từ nhiều đoạn ghi khác hơn để giảm nhiễu khi đo AP50 của lớp hiếm; (3) thử nghiệm riêng (tách khỏi chuỗi so sánh chính) việc unfreeze thêm một số tầng backbone sau khi tập nhãn đủ lớn hơn 65–80 ảnh.
