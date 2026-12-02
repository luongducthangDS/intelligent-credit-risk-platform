# Đánh giá Home Credit bằng dự đoán ngoài mẫu

## Bài toán và giao thức

Nhãn dương là khó khăn thanh toán theo định nghĩa Home Credit. Bộ dữ liệu có 307.511 hồ sơ và 24.825 ca dương. Dùng Average Precision (AP) làm chỉ số chính do mất cân bằng nhãn và báo thêm ROC-AUC. Kaggle chấm cuộc thi bằng ROC-AUC trên tập khác. [Định nghĩa và cách chấm của Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/overview/evaluation)

- Chia stratified shuffle 5 fold theo ID hồ sơ với seed 20261202. Trong mỗi fold, phần phát triển chia thành fit 75%, dừng sớm 12,5% và hiệu chỉnh 12,5%. Hai mô hình dùng cùng siêu tham số cố định, gồm độ sâu tối đa 7, 31 lá và learning rate 0,045. AP trên tập dừng sớm chọn số cây. Hồi quy logistic trên logit của điểm xác suất hiệu chỉnh đầu ra trên tập riêng.
- LightGBM chỉ dùng hồ sơ có 31 đặc trưng, gồm điểm tín dụng ngoài, thông tin khoản vay, thu nhập và số truy vấn đã ghi trên hồ sơ. Mô hình đầy đủ có 81 đặc trưng, thêm lịch sử từ bureau, hồ sơ vay trước và kỳ trả góp. Hai mô hình dùng cùng fold và cùng cách hiệu chỉnh.
- Quy tắc đối chứng xếp tỷ lệ trả góp/thu nhập từ cao xuống thấp. Giá trị thiếu được đưa vào đầu hàng đợi. Cả ba phương án xử lý hòa điểm bằng ID tăng dần. ID phục vụ nối và chia fold, nằm ngoài danh sách đặc trưng.

## Dữ liệu và thời điểm đặc trưng

Nguồn là sáu shard Parquet trên Hugging Face tại revision đã ghim. Đã đối soát SHA-256, kích thước, nhãn và ID. Thẻ mirror ghi Apache-2.0. Nguồn Kaggle ghi điều khoản cuộc thi. [Manifest](home-credit-hf-source.json) · [Điều khoản Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/rules)

- Mart có một dòng mỗi hồ sơ. Bureau giữ khoản bắt đầu trước ngày nộp. Trạng thái và dư nợ dùng bản ghi cập nhật đến ngày nộp. Lịch sử hồ sơ vay chỉ dùng quyết định trước thời điểm nộp.
- Kỳ trả góp phải đến hạn trước ngày nộp và khớp khóa hồ sơ + khoản vay trước. Tính tiền trả đúng hạn và số tiền đã thấy trước ngày nộp. Các bảng chất lượng ghi số dòng ngoài cohort và dòng thiếu khóa khớp trước khi tổng hợp.
- `application_date` trên mirror, nhãn và các trường nhân khẩu học trực tiếp nằm ngoài danh sách đặc trưng. Tín hiệu việc làm và điểm tín dụng có thể là biến đại diện. Các đặc trưng gia hạn, dư nợ và trả góp được mô tả trong [SQL](../sql/home_credit_research.sql).

## Kết quả toàn bộ dự đoán ngoài mẫu

| Phương án | AP | ROC-AUC | Brier sau hiệu chỉnh |
|---|---:|---:|---:|
| Quy tắc trả góp / thu nhập | 0,0840 | 0,5195 | — |
| LightGBM chỉ dùng hồ sơ | 0,2408 | 0,7574 | 0,06791 |
| **LightGBM dùng hồ sơ và lịch sử** | **0,2683** | **0,7780** | **0,06651** |

| Fold | Hồ sơ đánh giá | Ca dương | AP hồ sơ | AP đầy đủ | AUC hồ sơ | AUC đầy đủ | Số cây đầy đủ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 61.503 | 4.965 | 0,2404 | 0,2701 | 0,7590 | 0,7824 | 462 |
| 2 | 61.502 | 4.965 | 0,2377 | 0,2636 | 0,7570 | 0,7788 | 468 |
| 3 | 61.502 | 4.965 | 0,2454 | 0,2702 | 0,7590 | 0,7777 | 552 |
| 4 | 61.502 | 4.965 | 0,2368 | 0,2630 | 0,7547 | 0,7725 | 528 |
| 5 | 61.502 | 4.965 | 0,2458 | 0,2771 | 0,7573 | 0,7786 | 397 |

Các chỉ số toàn bộ được tính trên dự đoán ghép lại, có thể khác trung bình theo fold.

## So sánh tại cùng số lượt rà soát

| Tải theo fold | Hồ sơ rà soát mỗi phương án | Quy tắc · ca / recall | Hồ sơ · ca / recall | Hồ sơ và lịch sử · ca / recall |
|---|---:|---:|---:|---:|
| 1% | 3.075 | 234 / 0,9% | 1.419 / 5,7% | 1.563 / 6,3% |
| 5% | 15.375 | 1.249 / 5,0% | 5.032 / 20,3% | 5.506 / 22,2% |
| 10% | 30.750 | 2.521 / 10,2% | 8.242 / 33,2% | **9.042 / 36,4%** |
| 20% | 61.501 | 5.240 / 21,1% | 12.950 / 52,2% | 13.737 / 55,3% |
| 30% | 92.255 | 7.954 / 32,0% | 16.102 / 64,9% | 16.879 / 68,0% |

Mỗi fold chọn top-k theo điểm, với k là tải nhân số hồ sơ trong fold rồi làm tròn. Tất cả phương án có cùng k. Ở tải 10%, mô hình đầy đủ đạt precision **29,4%** và lift **3,64×** so với tỷ lệ ca dương toàn bộ. Thêm lịch sử phát hiện thêm **800 ca** so với LightGBM chỉ dùng hồ sơ. Chênh lệch recall là **3,22 điểm phần trăm**, với khoảng bootstrap ghép cặp 95% **2,72–3,68 điểm**. Khoảng này lấy mẫu lại các ca dương 2.000 lần, có điều kiện theo mô hình và danh sách ưu tiên đã cố định. Kịch bản đo hiệu quả ưu tiên offline.

## Calibration, SHAP và phân nhóm

Brier của mô hình đầy đủ là **0,06652** trước và **0,06651** sau hiệu chỉnh. Baseline dự đoán tỷ lệ ca dương từ tập fit của từng fold có Brier **0,07421**. TreeSHAP tính trên **5.120 hồ sơ ngoài mẫu** và khớp tổng đóng góp với raw margin. [Số liệu tổng hợp](home-credit-crossfit-evidence.json)

| Nhóm | Hồ sơ | Ca dương | Tỷ lệ ca dương | AUC hồ sơ | AUC đầy đủ | AP đầy đủ |
|---|---:|---:|---:|---:|---:|---:|
| Khoản vay tiền mặt | 278.232 | 23.221 | 8,3% | 0,757 | 0,778 | 0,274 |
| Khoản vay quay vòng | 29.279 | 1.604 | 5,5% | 0,745 | 0,765 | 0,174 |
| 0 điểm ngoài khả dụng | 172 | 14 | 8,1% | 0,699 | 0,726 | 0,440 |
| 1 điểm ngoài khả dụng | 36.737 | 3.645 | 9,9% | 0,734 | 0,765 | 0,293 |
| 2 điểm ngoài khả dụng | 161.013 | 13.168 | 8,2% | 0,756 | 0,776 | 0,271 |
| 3 điểm ngoài khả dụng | 109.589 | 7.998 | 7,3% | 0,765 | 0,782 | 0,252 |

AP phụ thuộc tỷ lệ ca dương. Nhóm thiếu cả ba điểm ngoài chỉ có 14 ca dương, nên kết quả nhóm này có độ bất định lớn.

## Giới hạn và tái lập

Kết quả áp dụng cho stratified CV trên tập lịch sử này. Thiếu ngày nộp thực có thể xác minh và khóa khách hàng dùng để nhóm nhiều hồ sơ của cùng một người. Điểm leaderboard, khả năng tổng quát hóa theo thời gian và hiệu quả can thiệp cần kiểm chứng riêng. [Bản thử nghiệm holdout trước](home-credit-benchmark.md)

Chạy `python -m credit_risk.crossfit --source data/home-credit-hf --output reports/home-credit-crossfit` với các tệp Parquet đã chuẩn bị. Kết quả gồm `evaluation.json` và `oof.parquet`, trong đó dự đoán từng hồ sơ lưu cục bộ. Dashboard cũng đọc được [số liệu công khai đã tổng hợp](home-credit-crossfit-evidence.json).
