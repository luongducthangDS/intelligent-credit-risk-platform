# Đặc trưng trước xét duyệt

| Đặc trưng | Cách tính | Nghiệp vụ |
|---|---|---|
| `reported_income` | Thu nhập khai báo, chỉ giữ giá trị dương | Quy mô nguồn thu |
| `credit_to_income` | Tiền tín dụng chia thu nhập | Quy mô khoản vay tương đối |
| `annuity_to_income` | Tiền trả góp chia thu nhập | Chỉ số gánh nặng tương đối theo kỳ của nguồn |
| `annuity_to_credit` | Tiền trả góp chia tiền tín dụng | Số tiền trả góp tương đối so với quy mô khoản vay |
| `bureau_loan_count` | Số tín dụng bên ngoài khởi tạo trước nộp | Chiều dài và mức độ sẵn có của lịch sử |
| `bureau_active_count` | Số khoản đang hoạt động với cập nhật không sau ngày nộp | Áp lực từ các nghĩa vụ tín dụng đang mở |
| `bureau_avg_days_overdue` | Ngày quá hạn trung bình trên các khoản có cập nhật hợp lệ | Tín hiệu chậm trả bên ngoài |
| `prior_application_count` | Số hồ sơ có ngày quyết định trước nộp | Mức độ tiếp xúc với đơn vị cho vay |
| `prior_approved_count` | Số hồ sơ trước có trạng thái Approved | Lịch sử được chấp thuận |
| `prior_refusal_rate` | Refused chia Approved cộng Refused | Lịch sử từ chối trên hồ sơ đã có một trong hai kết quả |
| `scheduled_installment_count` | Số kỳ có ngày đến hạn và dấu vết quan sát trước ngày nộp hoặc dòng kỳ chưa trả | Độ dày của lịch sử trả góp |
| `installment_late_ratio` | Kỳ có thiếu tiền tại hạn chia số kỳ quan sát | Tỷ lệ kỳ chậm hoặc còn thiếu |
| `installment_avg_days_late` | Trung bình khoảng cách tới lần trả muộn cuối được quan sát theo kỳ | Mức độ trễ của các kỳ có giao dịch muộn |

Các tỷ lệ dùng `AMT_ANNUITY` và `AMT_INCOME_TOTAL` theo đơn vị cung cấp trong nguồn. Chúng dùng để so sánh nội bộ dataset. Chưa diễn giải tỷ lệ như DTI tháng theo chuẩn ngân hàng. Giá trị null thể hiện đặc trưng chưa xác định. Một khoản đã có trước ngày nộp vẫn có thể thiếu cập nhật hợp lệ tại mốc đó.
