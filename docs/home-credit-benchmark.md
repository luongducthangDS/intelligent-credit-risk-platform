# Intelligent Credit Risk · Home Credit

> Phiên bản holdout trước. Xem [đánh giá ngoài mẫu 5 fold](home-credit-crossfit.md) để đọc benchmark chính.

Dự báo **khả năng gặp khó khăn thanh toán** trên hồ sơ vay và mô phỏng ưu tiên rà soát. DuckDB kết hợp bốn bảng có **307.511 hồ sơ** mang nhãn, **1.716.428** bản ghi bureau, **1.670.214** khoản vay trước và **13.605.401** dòng trả góp. Mart giữ một dòng mỗi hồ sơ.

## Kết quả holdout

Chia stratified theo ID hồ sơ với seed 42. Fit 184.506 hồ sơ, calibration 46.126, policy 30.751 và holdout **46.128**. Holdout có **3.724 ca dương** (8,07%). Tập policy chọn mô hình theo AP và khóa ngưỡng. Hai lượt dùng cùng ID holdout và nhãn để so sánh. Holdout đã được xem ở lượt cơ sở, nên kết quả so sánh vẫn cần xác nhận độc lập hoặc out-of-time.

| Mô hình | AP trên policy | AP holdout | ROC-AUC | KS | Brier sau hiệu chỉnh |
|---|---:|---:|---:|---:|---:|
| LightGBM cơ sở · 13 đặc trưng | 0,189 | 0,182 | 0,699 | 0,282 | 0,07079 |
| Logistic với đặc trưng hồ sơ mở rộng | 0,222 | 0,235 | 0,742 | 0,355 | 0,06846 |
| Logistic thêm lịch sử mở rộng | 0,236 | 0,243 | 0,752 | 0,375 | 0,06795 |
| Random Forest · 33 đặc trưng | 0,240 | 0,251 | 0,754 | 0,378 | 0,06774 |
| LightGBM cố định · 33 đặc trưng | 0,251 | 0,2655 | 0,764 | 0,388 | 0,06699 |
| **LightGBM tinh chỉnh · 33 đặc trưng** | **0,254** | **0,2677** | **0,766** | **0,396** | **0,06683** |

Từ cấu hình cơ sở sang cấu hình được chọn, AP tăng **0,086**, với khoảng bootstrap percentile 95% **0,075–0,097**. ROC-AUC tăng **0,067**, với khoảng **0,060–0,076**. Dùng 400 mẫu bootstrap ghép cặp theo hồ sơ. Phần lớn mức tăng xuất hiện khi thêm đặc trưng vào LightGBM cố định. Tinh chỉnh tăng thêm khoảng **0,0022 AP**. Tổng SHAP khớp raw margin trên holdout với sai số tối đa dưới `1e-7`.

## Cấu hình mô hình

Cấu hình mở rộng giữ 13 đặc trưng cơ sở và thêm điểm tín dụng ngoài, quy mô khoản vay, thời gian làm việc, truy vấn bureau, dư nợ đang hoạt động và lịch sử hồ sơ gần đây. Các giá trị dương ngoại lệ của `DAYS_EMPLOYED` được coi là thiếu. Tín hiệu dư nợ dùng bản ghi bureau cập nhật đến thời điểm nộp. SHAP xếp trung bình điểm tín dụng ngoài cao nhất theo độ lớn đóng góp.

Tách 36.902 hồ sơ từ tập fit để chọn cấu hình theo AP và dừng sớm. Sau khi chọn, huấn luyện lại trên đủ 184.506 hồ sơ fit. Calibration, policy và holdout vẫn tách riêng. [Tài liệu early stopping của LightGBM](https://lightgbm.readthedocs.io/en/latest/Python-Intro.html)

| Cấu hình | Độ sâu / số lá | Quan sát tối thiểu mỗi lá | Vòng tối ưu | AP validation |
|---|---:|---:|---:|---:|
| **Shallow** | **6 / 24** | **100** | **581** | **0,2489** |
| Balanced | 7 / 40 | 80 | 299 | 0,2471 |
| Deeper | 8 / 64 | 60 | 255 | 0,2477 |

Cấu hình được chọn dùng learning rate 0,035, L1 0,2, L2 8, lấy mẫu dòng và đặc trưng 90%. Brier trước và sau hiệu chỉnh lần lượt khoảng 0,06684 và 0,06683.

## Mô phỏng chính sách rà soát

Hai ngưỡng được khóa trên tập policy với mục tiêu đưa khoảng 30% hồ sơ vào rà soát.

| Phương án | Rà soát trên holdout | Ca phát hiện / tổng ca | Recall | Tỷ lệ biến cố trong nhóm duyệt mô phỏng |
|---|---:|---:|---:|---:|
| LightGBM tinh chỉnh | 13.712 / 46.128 · 29,7% | 2.454 / 3.724 | **65,9%** | 3,9% |
| Quy tắc trả góp / thu nhập | 13.708 / 46.128 · 29,7% | 1.136 / 3.724 | 30,5% | 8,0% |

Trên holdout, hai phương án chênh nhau 4 hồ sơ rà soát. Đây là so sánh offline. Dashboard cho thay đổi ngưỡng và LGD giả định. Tổn thất mô phỏng dùng số tiền tín dụng làm đại diện mức phơi nhiễm.

[Danh mục](hc-hf-portfolio.png) · [Đánh giá mô hình](hc-hf-model-evaluation.png) · [Mô phỏng xét duyệt](hc-hf-policy.png)

![Mô phỏng xét duyệt trên benchmark Home Credit](hc-hf-policy.png)

## Nguồn dữ liệu và giới hạn

Benchmark dùng bản Parquet trên Hugging Face do `mohameddhameem` đăng tại revision `0c3a5ef31b39190ca2ac649d79b42c7f5b078227`. Sáu tệp đã đối chiếu kích thước và SHA-256 với metadata của revision. Số hồ sơ, ID duy nhất và nhãn được kiểm tra. Chưa có bản CSV Kaggle để đối chiếu từng dòng. Thẻ mirror ghi Apache-2.0. Nguồn gốc Kaggle ghi áp dụng điều khoản cuộc thi. [Bản dữ liệu đã ghim](https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk/tree/0c3a5ef31b39190ca2ac649d79b42c7f5b078227) · [Nguồn Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) · [Điều khoản Home Credit](https://www.kaggle.com/competitions/home-credit-default-risk/rules)

- `application_date` có trên mirror và nằm ngoài tập đặc trưng. Lịch sử dùng các trường ngày tương đối.
- Pipeline ghi riêng 1.250.826 dòng trả góp thiếu khóa khớp với bảng khoản vay trước. Chúng nằm ngoài phần tổng hợp đặc trưng. Báo cáo chất lượng cũng ghi số bản ghi ngoài cohort có nhãn và kỳ trả không thỏa điều kiện sử dụng.
- `TARGET` mô tả khó khăn thanh toán theo định nghĩa của bộ dữ liệu. Kết quả mô phỏng chưa đo tác động kinh doanh sau triển khai.

## Chạy lại trên Windows

Dùng Python 3.11. Chuẩn bị sáu Parquet theo [hợp đồng dữ liệu](../data/README.md) và [manifest có checksum](home-credit-hf-source.json).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m credit_risk --home-credit-hf data/home-credit-hf --hf-profile enriched --output reports/home-credit-hf-enriched-replay
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Dùng `--hf-profile core` để chạy cấu hình 13 đặc trưng. Báo cáo cơ sở và cấu hình mới có ở `reports/home-credit-hf/` và `reports/home-credit-hf-enriched/`. AP, ROC-AUC, Brier, hai quy tắc rà soát và SHAP đã được tính lại từ các tệp holdout. Dữ liệu thô và dự đoán từng hồ sơ lưu trong thư mục được Git bỏ qua.

[Thiết kế pipeline](SRS.md) · [Thí nghiệm riêng trên UCI](uci-benchmark.md)
