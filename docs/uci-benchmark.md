# Benchmark UCI · Rủi ro thẻ tín dụng

Dự báo **không trả đúng hạn tháng tới** để ưu tiên rà soát danh mục thẻ tín dụng. DuckDB chuẩn hóa sáu tháng lịch sử của **30.000 khách hàng** thành 180.000 bản ghi khách hàng-tháng rồi tổng hợp về một dòng mỗi khách. Nguồn là dữ liệu thực tế tại Đài Loan do I-Cheng Yeh cung cấp, giấy phép CC BY 4.0. [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

## Kết quả holdout

Holdout có **4.500 khách hàng**, gồm **995** trường hợp không trả đúng hạn. Seed 42. Tập policy dùng để chọn mô hình theo Average Precision (AP) và khóa ngưỡng trước khi xem holdout.

| Mô hình | AP trên policy | AP holdout | ROC-AUC | KS | Brier sau hiệu chỉnh |
|---|---:|---:|---:|---:|---:|
| Logistic theo hạn mức và sao kê gần nhất | 0,280 | 0,288 | 0,610 | 0,183 | 0,16813 |
| Logistic có lịch sử 6 tháng | 0,524 | 0,516 | 0,760 | 0,412 | 0,13944 |
| **Random Forest được chọn** | **0,560** | **0,554** | **0,779** | **0,422** | **0,13522** |
| LightGBM | 0,554 | 0,547 | 0,773 | 0,419 | 0,13644 |

Brier của Random Forest trước và sau hiệu chỉnh lần lượt là 0,13521 và 0,13522. Hiệu chỉnh sigmoid trên tập riêng cho kết quả gần như ngang điểm gốc. SHAP dùng LightGBM để phân tích đặc trưng, với sai số cộng dồn tối đa dưới `1e-7` so với raw margin.

## Ưu tiên rà soát khi nguồn lực có hạn

Khóa riêng hai ngưỡng trên tập policy với mục tiêu rà soát 20%. Bảng dưới ghi số thực tế đạt trên holdout.

| Phương án | Khách được rà soát | Ca phát hiện / tổng ca | Recall | Tỷ lệ không trả đúng hạn ngoài nhóm ưu tiên |
|---|---:|---:|---:|---:|
| Random Forest | 916 / 4.500 · 20,4% | 517 / 995 | 52,0% | 13,3% |
| Quy tắc số dư sao kê / hạn mức | 882 / 4.500 · 19,6% | 232 / 995 | 23,3% | 21,1% |

Đây là mô phỏng offline với tải rà soát tương đương. Simulator cho điều chỉnh ngưỡng và LGD. Tổn thất minh họa của nhóm theo dõi thường kỳ dùng xác suất dự báo × LGD giả định × số dư sao kê tháng 9 làm đại diện mức phơi nhiễm.

## Dashboard

[Danh mục](uci-portfolio.png) · [Đánh giá mô hình](uci-model-evaluation.png) · [Mô phỏng rà soát](uci-policy.png)

![Mô phỏng rà soát trên dữ liệu UCI](uci-policy.png)

## Chạy lại

Đã kiểm tra với Python 3.11. Bản trên máy đã có lượt chạy `reports/uci-credit-cards/` và có thể mở trực tiếp qua Streamlit. Dùng đường dẫn đầu ra mới khi tái chạy.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/uci | Out-Null
Invoke-WebRequest https://archive.ics.uci.edu/static/public/350/data.csv -OutFile data/uci/credit-card-clients.csv
.\.venv\Scripts\python.exe -m credit_risk --uci data/uci/credit-card-clients.csv --output reports/uci-credit-cards
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Luồng UCI dùng sao kê và lịch sử trả nợ tháng 4–9/2005 để dự báo nhãn tháng kế tiếp. Tập fit, hiệu chỉnh, policy và holdout chia stratified theo tỷ lệ 60/15/10/15. Toàn bộ khách hàng có cùng mốc quan sát. Khả năng tổng quát hóa theo thời gian, thị trường và ngân hàng cần được kiểm tra trên dữ liệu phù hợp. [Model card](model-card.md) · [Nguồn, hợp đồng dữ liệu và chế độ demo](../data/README.md) · [Các tệp kết quả](../reports/README.md)
