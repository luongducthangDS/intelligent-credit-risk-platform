# Model card · UCI Default of Credit Card Clients

**Mục đích.** Xếp hạng rủi ro không trả đúng hạn tháng tới nhằm ưu tiên rà soát khách hàng thẻ trong một mô phỏng offline. Dữ liệu gồm 30.000 khách hàng tại Đài Loan, với lịch sử tháng 4–9/2005. Nguồn [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), I-Cheng Yeh, DOI 10.24432/C55S3H, CC BY 4.0.

**Mô hình.** So sánh logistic theo hạn mức và sao kê gần nhất, logistic thêm lịch sử sáu tháng, Random Forest và LightGBM. Hai mô hình logistic giúp đo phần đóng góp của lịch sử trên cùng kiến trúc. Loại ID, nhãn và cột nhân khẩu khỏi feature. Với lịch sử, dùng trạng thái trả nợ, mức sử dụng hạn mức và tổng hợp khoản tiền đã trả. Mẫu số bằng 0 giữ null.

**Đánh giá.** Stratified theo khách hàng thành fit 18.000, calibration 4.500, policy 3.000 và holdout 4.500. Fit pipeline biến đổi và mô hình trên tập fit, hiệu chỉnh sigmoid trên calibration, chọn mô hình theo AP và khóa ngưỡng trên policy. Random Forest được chọn, đạt AP 0,554 và ROC-AUC 0,779 trên holdout có 995 ca. Brier gốc 0,13521 và Brier sau hiệu chỉnh 0,13522. Đóng góp SHAP của LightGBM cộng khớp raw margin ở sai số tối đa dưới `1e-7`.

**Giới hạn.** Các quan sát chia train/test có chung mốc dự báo, nên cần thêm dữ liệu tương lai cho kiểm thử out-of-time. Bỏ cột nhân khẩu vẫn có thể để lại proxy. Kết quả mô phỏng mang tính mô tả, chưa đo tác động của việc can thiệp. Tổn thất minh họa dùng số dư sao kê làm đại diện mức phơi nhiễm và LGD giả định, theo đơn vị NTD.
