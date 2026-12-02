# PRD · Intelligent Credit Risk

Người dùng chính là chuyên viên phân tích và quản trị rủi ro. Nhà tuyển dụng có thể đọc README để hiểu câu hỏi nghiệp vụ, luồng đánh giá và bằng chứng của từng kết quả.

| Phạm vi | Trải nghiệm | Tiêu chí nghiệm thu |
|---|---|---|
| P0 · Nạp dữ liệu | Chỉ đường dẫn bốn tệp CSV vào pipeline | Thiếu tệp, khóa cha trùng hay nhãn khác 0/1 báo lỗi. Số dòng nguồn và tỷ lệ thiếu được lưu |
| P0 · Hiểu dữ liệu | Xem grain, KPI và tỷ lệ theo nhóm với Wilson 95% | Tổng hồ sơ theo nhóm khớp mart. Mẫu số hiển thị rõ, kể cả nhóm chưa có thu nhập hợp lệ |
| P0 · Đánh giá | Benchmark logistic, Random Forest và LightGBM cùng holdout | Có AP, ROC-AUC, KS, Brier và recall theo ngưỡng khóa trước test. Baseline không đổi theo tập test |
| P0 · Giải thích | Xem tác động tổng thể và phân rã điểm hồ sơ | Tổng SHAP và base value khớp raw margin trong sai số số học |
| P0 · Mô phỏng | Chọn ngưỡng và LGD, xem tỷ lệ duyệt, tỷ lệ biến cố trong nhóm duyệt và tổn thất giả định | Thay đổi LGD theo tỷ lệ tuyến tính. Ngưỡng tăng dẫn đến số hồ sơ duyệt không giảm. Có rule đối chứng và các giả định |
| P1 · So sánh mở rộng | Đo hiệu năng theo nhóm và thời gian nếu có dữ liệu thích hợp | Có cỡ mẫu và giới hạn đánh giá. Cần mốc thời gian đáng tin cậy để kết luận out-of-time |
| P2 · Tích hợp | API, AI Copilot và cloud sau khi có kết quả thực nghiệm | Nếu thêm Copilot thì số liệu trả về phải có dữ liệu nguồn, truy vấn chỉ đọc và đối soát độc lập |

## Các phase

1. **Nền dữ liệu** · Khóa từ điển, kiểm tra grain, feature SQL và báo cáo chất lượng.
2. **Mô hình** · Benchmark, ablation bỏ lịch sử, calibration, holdout và SHAP.
3. **Sản phẩm** · Simulator, dashboard, kiểm thử và hướng dẫn demo. Xác nhận KPI với test đầu-cuối.
4. **Minh chứng portfolio** · Chạy Home Credit gốc, kiểm tra cỡ mẫu và giả định, ghi model card theo kết quả, chọn ảnh demo và cập nhật CV khi có số liệu.
