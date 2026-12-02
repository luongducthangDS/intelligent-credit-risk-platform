# BRD · Hỗ trợ đánh giá rủi ro khoản vay

## Vấn đề nghiệp vụ

Chuyên viên rủi ro cần đánh giá hồ sơ tại thời điểm nộp và khảo sát ảnh hưởng của ngưỡng xét duyệt đến độ phủ, tỷ lệ biến cố và tổn thất giả định. Trong phạm vi portfolio, chuyên viên dùng kết quả để chọn kịch bản cần phân tích thêm. Chủ sở hữu quyết định tín dụng thực tế là tổ chức cho vay.

| Bên sử dụng | Câu hỏi cần trả lời | Bằng chứng |
|---|---|---|
| Phân tích tín dụng | Phân khúc nào có tỷ lệ khó khăn thanh toán cao? | Tỷ lệ, mẫu số, khoảng tin cậy và nhóm chưa có dữ liệu |
| Phát triển mô hình | Lịch sử tín dụng và trả góp có cải thiện xếp hạng rủi ro? | So sánh logistic với LightGBM và so sánh khi bổ sung đặc trưng lịch sử trên cùng holdout |
| Quản lý danh mục | Khi thay đổi ngưỡng, bao nhiêu hồ sơ còn được chấp nhận và bao nhiêu biến cố được đưa vào rà soát? | Đường cong phê duyệt, tỷ lệ bỏ sót, đối chứng tỷ lệ trả góp trên thu nhập |
| Kiểm soát mô hình | Tại sao điểm của một hồ sơ thay đổi? | Đặc trưng tại thời điểm nộp, SHAP trên raw margin và đối soát cộng dồn |

## Định nghĩa KPI

- Tỷ lệ biến cố quan sát bằng số hồ sơ có `TARGET=1` chia tổng hồ sơ trong nhóm. TARGET biểu diễn khó khăn thanh toán theo nguồn.
- Tỷ lệ duyệt mô phỏng bằng hồ sơ có điểm không vượt ngưỡng chia toàn bộ hồ sơ trong holdout. Với rule so sánh, hồ sơ thiếu tỷ lệ trả góp trên thu nhập được chuyển rà soát.
- Recall rà soát bằng biến cố được đánh dấu chia tổng số biến cố quan sát. Tỷ lệ từ chối hồ sơ tốt chia số hồ sơ không gặp biến cố.
- Tổn thất mô phỏng bằng tổng xác suất biến cố đã hiệu chỉnh nhân LGD giả định và số tiền tín dụng được duyệt làm đại diện EAD. Đơn vị là đơn vị tiền của dataset. Kết quả chỉ dùng để so độ nhạy theo kịch bản.
- ROC-AUC và Average Precision đo xếp hạng. KS đo khoảng cách tối đa giữa TPR và FPR. Brier Score và biểu đồ reliability kiểm tra dự báo xác suất.

## Điều kiện hoàn thành

Có thể chạy lại từ bốn bảng đầu vào, kiểm tra được các đặc trưng tại thời điểm đánh giá, so sánh mô hình trên cùng holdout và giải thích chênh lệch giữa các kịch bản. Các chỉ số đưa vào CV phải dẫn về kết quả chạy trên dữ liệu gốc trừ khi mô tả rõ là demo mô phỏng.
