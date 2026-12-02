# Intelligent Credit Risk · Home Credit

Dự án Data Science dự báo khó khăn thanh toán và ưu tiên rà soát hồ sơ vay. Pipeline Python, DuckDB SQL và LightGBM kết hợp **4 bảng nguồn** thành một mart có **307.511 hồ sơ**, với **33 đặc trưng** ở cấu hình được chọn.

## Benchmark trên 46.128 hồ sơ holdout

| Cấu hình | Average Precision | ROC-AUC |
|---|---:|---:|
| LightGBM cơ sở · 13 đặc trưng | 0,182 | 0,699 |
| LightGBM cố định · 33 đặc trưng | 0,2655 | 0,764 |
| **LightGBM tinh chỉnh · 33 đặc trưng** | **0,268** | **0,766** |

Với tải rà soát **29,7%**, LightGBM phát hiện **2.454/3.724 ca (65,9%)**. Quy tắc trả góp trên thu nhập phát hiện **1.136 ca (30,5%)** và rà soát ít hơn 4 hồ sơ. Hai ngưỡng được khóa trên tập policy. [Thiết kế đánh giá, cấu hình và bảng đầy đủ](docs/home-credit-benchmark.md) · [Số liệu tổng hợp](docs/home-credit-benchmark-metrics.json)

## Dashboard

| Danh mục | Đánh giá mô hình | Mô phỏng xét duyệt |
|---|---|---|
| [![Phân khúc và KPI](docs/hc-hf-portfolio.png)](docs/hc-hf-portfolio.png) | [![Benchmark, calibration và SHAP](docs/hc-hf-model-evaluation.png)](docs/hc-hf-model-evaluation.png) | [![Hiệu quả rà soát theo ngưỡng và LGD](docs/hc-hf-policy.png)](docs/hc-hf-policy.png) |

## Tái lập

Cài môi trường Python 3.11. Chuẩn bị bốn bảng theo [hướng dẫn và checksum](data/README.md), hoặc chạy demo mô phỏng để xem dashboard.

```powershell
python -m pip install -r requirements.txt
python -m credit_risk --home-credit-hf data/home-credit-hf --hf-profile enriched --output reports/home-credit-hf-enriched
python -m streamlit run app.py
```

Chạy demo bằng `python -m credit_risk --demo --output reports/demo`. Chạy kiểm thử bằng `python -m unittest discover -s tests -v`.

Benchmark dùng bản Home Credit trên Hugging Face tại revision đã ghim. Pipeline bỏ cột `application_date` của bản này và dùng các trường ngày tương đối có sẵn để xây đặc trưng lịch sử. Kết quả là đánh giá offline trên cùng holdout đã dùng ở lượt cơ sở. [Nguồn dữ liệu](https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk/tree/0c3a5ef31b39190ca2ac649d79b42c7f5b078227) · [Điều khoản của nguồn Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/rules)
