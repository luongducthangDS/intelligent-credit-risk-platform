# SRS · Dữ liệu, mô hình và báo cáo

## Luồng

```mermaid
flowchart LR
  A["Bốn CSV Home Credit"] --> B["DuckDB · staging có kiểu"]
  B --> C["Kiểm tra khóa, null và mốc thông tin"]
  C --> D["Tổng hợp từng nguồn về một hồ sơ"]
  D --> E["Mart · mỗi hồ sơ một dòng"]
  E --> F["Fit / calibration / policy / holdout"]
  F --> G["Benchmark và SHAP"]
  G --> H["KPI và mô phỏng · Streamlit"]
```

## Hợp đồng dữ liệu

- Staging lưu bốn bảng với tên nguồn. Mart dùng `application_id` làm khóa và giữ `target` cho đánh giá. ID, target và EAD gốc bị loại khỏi feature allowlist. SQL tổng hợp riêng từng bảng con trước khi join nhằm tránh nhân bản hồ sơ.
- `DAYS_CREDIT<0`, `DAYS_DECISION<0` và kỳ đến hạn `DAYS_INSTALMENT<0` xác định lịch sử có trước lúc nộp. Chỉ giữ dòng thanh toán có `DAYS_ENTRY_PAYMENT<0` hoặc dòng chưa trả có cả ngày và số tiền thanh toán trống. Dòng chỉ xuất hiện qua thanh toán từ ngày nộp trở đi không xác lập kỳ trả trước đó. Ngày dùng đơn vị ngày tương đối. Hồ sơ cha chưa khớp và các khoản không đáp ứng mốc được ghi trong báo cáo.
- Dữ liệu trả góp gộp các lần trả theo khoản vay, phiên bản, số kỳ và ngày đến hạn. Phần còn thiếu tại ngày đến hạn được tính theo tổng tiền đã trả đến ngày đó. Ngày trả trễ trung bình dùng các khoản có thanh toán muộn được quan sát trước ngày nộp. Không gán ngày thanh toán cho kỳ còn thiếu.
- Không có lịch sử thì count bằng 0 và tỷ lệ không xác định để null. Tỷ lệ tài chính có mẫu số dương. Nhân khẩu học như giới tính và tuổi nằm ngoài feature allowlist.
- Giá trị không số trong các cột dùng trực tiếp làm pipeline dừng. Một `application_id` xuất hiện một lần. ID hồ sơ ở bảng con phải có giá trị. Các dòng trả góp không khớp khóa khoản vay lịch sử được đếm và loại. Không yêu cầu bảng con chỉ có ID từ train vì nguồn còn bao gồm tập Kaggle không nhãn.
- EDA tổng hợp theo nhóm annuity-to-income với các ranh giới 10%, 20% và 35% được khai báo trước. Wilson 95% là ước lượng mô tả theo mô hình nhị thức.

## Tách dữ liệu và đối chứng

- Chia stratified 60% fit, 15% calibration, 10% chọn mô hình và ngưỡng, 15% holdout với một seed. Dataset không có mốc ngày nộp đủ tin cậy để kiểm thử theo thời gian. Fit preprocessor và estimator trên tập fit. Hiệu chỉnh sigmoid trên calibration. Chọn mô hình theo AP trên tập policy, khóa ngưỡng gần mức duyệt mục tiêu 70% nhất trên cùng tập. Báo cáo holdout dùng một lần cho đánh giá.
- So sánh logistic chỉ dùng dữ liệu hồ sơ, logistic đầy đủ, Random Forest và LightGBM. Chênh lệch giữa hai logistic đo bổ sung lịch sử cho logistic trong thiết kế này. Rule đối chứng xếp hồ sơ theo annuity-to-income, ngưỡng cũng lấy từ tập policy. Hai chính sách có thể đạt độ phủ khác nhau trên holdout vì dịch chuyển phân phối, tie và dữ liệu thiếu.
- Tổn thất giả định của cả hai chính sách dùng chung xác suất từ mô hình được chọn để so sánh tập hồ sơ duyệt. LightGBM SHAP dùng `pred_contrib` cho raw margin của LightGBM. Mô hình điều khiển simulator là mô hình được chọn trên tập policy, nêu riêng nếu khác LightGBM. Xác suất đã hiệu chỉnh của chính sách có thang khác raw margin.

## Chạy và kiểm chứng

Pipeline chạy offline với CPU và thư mục cục bộ. Cùng tệp đầu vào, seed và phiên bản thư viện cho phép tái lập kết quả. Ghi đầu ra vào thư mục tạm cùng ổ đĩa và chỉ công bố thư mục sau khi hoàn tất. Dashboard chỉ đọc kết quả. Kiểm thử grain, mốc thời gian, dữ liệu thiếu, phân tách, SHAP và bất biến simulator bằng dữ liệu mô phỏng có seed.
