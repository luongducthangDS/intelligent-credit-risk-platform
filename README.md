# Home Credit · Ưu tiên rà soát hồ sơ tín dụng

Dự đoán hồ sơ có nguy cơ gặp khó khăn thanh toán và xếp thứ tự rà soát khi nguồn lực có hạn. Pipeline tổng hợp bốn bảng bằng DuckDB SQL, sau đó so sánh hai cấu hình LightGBM có và không có lịch sử khoản vay.

## Kết quả ngoài mẫu

Mỗi hồ sơ trong **307.511 hồ sơ có nhãn** được dự đoán đúng một lần trên fold ngoài. Tỷ lệ ca dương là **8,07%**.

| Phương án | Average Precision | ROC-AUC | Brier sau hiệu chỉnh |
|---|---:|---:|---:|
| Quy tắc trả góp / thu nhập | 0,084 | 0,520 | — |
| LightGBM chỉ dùng thông tin hồ sơ | 0,241 | 0,757 | 0,06791 |
| **LightGBM dùng hồ sơ và lịch sử** | **0,268** | **0,778** | **0,06651** |

Ở tải rà soát **10%**, mỗi phương án rà soát đúng **30.750 hồ sơ**. Mô hình dùng lịch sử phát hiện **9.042 ca (36,4% recall)**, thêm **800 ca** so với LightGBM chỉ dùng hồ sơ. Precision của mô hình đầy đủ là **29,4%**. [Phương pháp, kết quả theo fold và các mức tải](docs/home-credit-crossfit.md) · [Số liệu tổng hợp JSON](docs/home-credit-crossfit-evidence.json)

## Dashboard

| Xếp hạng rủi ro | Tải rà soát | Calibration và SHAP |
|---|---|---|
| [![AP qua năm fold](docs/hc-oof-ranking.png)](docs/hc-oof-ranking.png) | [![Recall tại cùng số lượt rà soát](docs/hc-oof-capacity.png)](docs/hc-oof-capacity.png) | [![Calibration và đóng góp SHAP](docs/hc-oof-diagnostics.png)](docs/hc-oof-diagnostics.png) |

## Chạy lại

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Dashboard mặc định đọc số liệu tổng hợp. Để huấn luyện lại, tải sáu shard đã ghim theo [hướng dẫn dữ liệu](data/README.md), rồi chạy:

```powershell
python -m credit_risk.crossfit --source data/home-credit-hf --output reports/home-credit-crossfit
python -m unittest discover -s tests -v
```

Các fold được chia stratified theo ID hồ sơ. Kết quả đo hiệu quả xếp hạng trên dữ liệu lịch sử, với khả năng tổng quát hóa theo thời gian và tác động sau can thiệp còn chưa được đo. [Định nghĩa và cách chấm Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/overview/evaluation) · [Manifest bản mirror](docs/home-credit-hf-source.json)
