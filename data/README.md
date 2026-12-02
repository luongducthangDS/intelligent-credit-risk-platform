# Dữ liệu đầu vào

## Home Credit Default Risk · Parquet

Benchmark chính dùng bốn bảng Home Credit từ bản Hugging Face được ghim revision. Tệp nguồn, kích thước và SHA-256 của từng shard có trong [manifest](../docs/home-credit-hf-source.json). Bảng `application_train_dated` được lưu trong thư mục `application_train/`. Cột `application_date` nằm ngoài phép chiếu đầu vào của mô hình. [Bản dữ liệu](https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk/tree/0c3a5ef31b39190ca2ac649d79b42c7f5b078227)

Từ thư mục gốc dự án, dùng manifest để tải đúng tệp và kiểm tra checksum.

```powershell
$sourceManifest = Get-Content docs/home-credit-hf-source.json -Raw | ConvertFrom-Json
foreach ($file in $sourceManifest.files) {
    $target = Join-Path 'data/home-credit-hf' $file.file
    New-Item -ItemType Directory -Force (Split-Path -Parent $target) | Out-Null
    Invoke-WebRequest -Uri $file.source -OutFile $target
    if ((Get-FileHash -Algorithm SHA256 $target).Hash -ne $file.sha256) {
        throw "SHA-256 mismatch: $target"
    }
}
```

## Benchmark UCI

**Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. DOI 10.24432/C55S3H. CC BY 4.0.** [Trang dữ liệu](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [CSV chính thức](https://archive.ics.uci.edu/static/public/350/data.csv)

- Đặt CSV ở `data/uci/credit-card-clients.csv` và chạy với `--uci`. SHA-256 của bản dùng trong benchmark là `45bcf4df62ff2e237a74eb155cabfb4bbbc171219a0637daef44fdad07503dd0`.
- Khóa nguồn `ID` đại diện một khách hàng. Nhãn `Y` ghi nhận không trả đúng hạn tháng tới. `X1` là hạn mức, `X6–X11` là trạng thái trả nợ, `X12–X17` là số dư sao kê, `X18–X23` là số tiền trả. Các nhóm tháng xếp gần nhất trước, từ tháng 9 đến tháng 4/2005.
- Chuẩn hóa lịch sử sang grain khách hàng-tháng rồi tổng hợp về khách hàng. Điều chỉnh số dư âm về 0 khi tính tỷ lệ sử dụng và mức phơi nhiễm đại diện. Tháng có trạng thái trả chậm dương được tính là tháng có chậm trả. Tỷ lệ tiền trả trên tổng số dư giữ null khi mẫu số bằng 0.
- Dữ liệu thô và dự đoán theo từng khách được lưu cục bộ và Git bỏ qua. Giấy phép dữ liệu cho phép thích nghi và sử dụng với ghi công phù hợp.

## Demo schema Home Credit

`--demo` tự tạo fixture mô phỏng tương thích schema Home Credit. Lượt chạy này dùng để kiểm thử pipeline và minh họa phương án xét duyệt khoản vay. Luồng `--data` nhận bốn CSV `application_train.csv`, `bureau.csv`, `previous_application.csv` và `installments_payments.csv`. Điều khoản riêng của Home Credit giới hạn việc dùng dữ liệu gốc trong phạm vi cuộc thi. Kết quả UCI được ghi trong benchmark riêng. [Điều khoản Home Credit](https://www.kaggle.com/competitions/home-credit-default-risk/rules)
