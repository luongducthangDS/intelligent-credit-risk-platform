# Đầu ra

Mỗi lệnh tạo một thư mục chạy mới. Chọn một đường dẫn chưa tồn tại để chạy lại.

- `quality.json` lưu số dòng, đối soát grain, trường thiếu và các dòng bị loại bởi mốc thời gian.
- `metrics.json` lưu nguồn, seed, lựa chọn mô hình và chỉ số của từng tập.
- `segments.csv` phân tầng theo tỷ lệ tiền trả góp trên thu nhập; số lượng, tỷ lệ biến cố và khoảng tin cậy Wilson 95%.
- `calibration.csv`, `policy.csv`, `feature_importance.csv` lưu minh chứng tổng hợp.
- `holdout.parquet` và `explanations.parquet` dùng tại máy cho simulator và giải thích cục bộ.
