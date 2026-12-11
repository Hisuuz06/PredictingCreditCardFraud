# Data dictionary — Predicting Credit Card Fraud

Nguồn: các CSV hiện có trong `data/raw/` và danh sách đặc trưng trong `features/feature_config.py`.
Mỗi dòng biểu diễn một bản ghi giao dịch. Train có nhãn `is_fraud`; test không có nhãn.
**Mô tả nghiệp vụ được suy luận từ tên cột và giá trị quan sát, chưa được xác nhận bằng tài liệu chính thức của bộ dữ liệu.**
Miền quan sát dưới đây chỉ thuộc train hiện tại, không phải giới hạn hợp lệ cho dữ liệu tương lai.

## Vai trò và ý nghĩa các cột

| column | role | unit | description_inferred | notes |
| --- | --- | --- | --- | --- |
| id | id | ID | Định danh bản ghi giao dịch | Không dùng làm feature; dùng để ghép folds/dự đoán. |
| amount_usd | numeric | USD | Số tiền giao dịch | Có thể thử log1p; không tự loại các giao dịch lớn. |
| hours_since_last_txn | numeric | giờ | Khoảng cách tới giao dịch trước | Chưa rõ giao dịch trước được xác định theo thẻ hay khách hàng. |
| txn_count_last_24h | numeric | lần | Số giao dịch trong 24 giờ gần nhất | Chưa rõ thực thể tổng hợp và có tính giao dịch hiện tại hay không. |
| distance_from_home_km | numeric | km | Khoảng cách giao dịch so với nhà | Chưa có định nghĩa vị trí hoặc cách tính khoảng cách. |
| card_age_months | numeric | tháng | Tuổi thẻ | Không phải tuổi khách hàng. |
| customer_age | numeric | năm | Tuổi khách hàng | Không có customer_id để kiểm tra các bản ghi cùng người. |
| account_balance_usd | numeric | USD | Số dư tài khoản | Chưa xác nhận thời điểm số dư trước hay sau giao dịch. |
| cvv_retry_count | numeric | lần | Số lần thử lại CVV | Cần xác nhận giá trị có sẵn tại thời điểm dự đoán. |
| velocity_score | numeric | điểm | Điểm phản ánh tần suất/tốc độ giao dịch | Công thức, thang điểm và nguồn tạo chưa được cung cấp. |
| time_of_day_hour | numeric | giờ 0–23 | Giờ trong ngày | Chưa biết múi giờ; có thể thử sin/cos theo chu kỳ 24 giờ. |
| day_of_week | numeric | mã 0–6 | Ngày trong tuần | Không suy diễn 0 là Thứ Hai khi chưa có tài liệu xác nhận. |
| merchant_risk_score | numeric | điểm | Điểm rủi ro của merchant | Chưa có công thức; cần kiểm tra nguồn và thời điểm tạo để loại trừ leakage. |
| prior_disputes | numeric | lần | Số tranh chấp trước đó | Chưa rõ cửa sổ lịch sử và thực thể tổng hợp. |
| merchant_category | categorical | danh mục | Nhóm ngành hàng của merchant | Mã hóa từ fold train; xử lý danh mục chưa gặp. |
| card_type | categorical | danh mục | Loại/nhãn mạng thẻ | Không phải định danh thẻ. |
| auth_method | categorical | danh mục | Phương thức xác thực | No Authentication là một mức danh mục hợp lệ, không phải missing. |
| channel | categorical | danh mục | Kênh thực hiện giao dịch | Không suy diễn thứ tự cho các mức. |
| device_type | categorical | danh mục | Loại thiết bị | Không có device_id để chia theo thiết bị. |
| is_foreign_transaction | boolean | boolean | Cờ giao dịch nước ngoài | Tiêu chí nước ngoài chưa được mô tả. |
| is_new_merchant | boolean | boolean | Cờ merchant mới | Chưa rõ mới đối với khách hàng, thẻ hay hệ thống. |
| used_vpn | boolean | boolean | Cờ sử dụng VPN | Cần xác nhận cách phát hiện và thời điểm quan sát. |
| ip_country_mismatch | boolean | boolean | Cờ quốc gia IP không khớp | Chưa rõ quốc gia được dùng làm đối chiếu. |
| billing_shipping_mismatch | boolean | boolean | Cờ thông tin thanh toán/giao hàng không khớp | Chưa có quy tắc so sánh chi tiết. |
| is_ai_generated_scam_attempt | boolean | boolean | Cờ nghi vấn lừa đảo do AI tạo | Cần xác nhận đây là tín hiệu có sẵn trước nhãn, tránh sử dụng thông tin hậu kiểm. |
| is_fraud | target | nhãn 0/1 | Nhãn gian lận: 1 gian lận, 0 hợp lệ | Chỉ có trong train; ép kiểu int sau khi xác thực miền giá trị. |

## Kiểu dữ liệu và miền quan sát

| column | dtype_train | dtype_test | train_nunique | train_missing | test_missing | observed_train_domain |
| --- | --- | --- | --- | --- | --- | --- |
| id | int64 | int64 | 699960 | 0 | 0 | [0, 699959] |
| amount_usd | float64 | float64 | 13387 | 0 | 0 | [1, 6872.69] |
| hours_since_last_txn | float64 | float64 | 3633 | 0 | 0 | [0.01, 51.98] |
| txn_count_last_24h | int64 | int64 | 12 | 0 | 0 | [0, 11] |
| distance_from_home_km | float64 | float64 | 4365 | 0 | 0 | [0, 57.93] |
| card_age_months | int64 | int64 | 49 | 0 | 0 | [25, 73] |
| customer_age | int64 | int64 | 64 | 0 | 0 | [18, 81] |
| account_balance_usd | float64 | float64 | 43317 | 0 | 0 | [58.25, 99701.4] |
| cvv_retry_count | int64 | int64 | 4 | 0 | 0 | [0, 3] |
| velocity_score | float64 | float64 | 666 | 0 | 0 | [0, 72.9] |
| time_of_day_hour | int64 | int64 | 24 | 0 | 0 | [0, 23] |
| day_of_week | int64 | int64 | 7 | 0 | 0 | [0, 6] |
| merchant_risk_score | float64 | float64 | 950 | 0 | 0 | [0, 100] |
| prior_disputes | int64 | int64 | 5 | 0 | 0 | [0, 4] |
| merchant_category | str | str | 12 | 0 | 0 | Crypto Exchange, Electronics, Fuel, Gaming, Gift Cards, Groceries, Healthcare, Online Retail, Restaurants, Streaming, Travel, Utilities |
| card_type | str | str | 5 | 0 | 0 | Amex, Discover, Mastercard, RuPay, Visa |
| auth_method | str | str | 5 | 0 | 0 | 3D Secure, Biometric, No Authentication, OTP, PIN |
| channel | str | str | 5 | 0 | 0 | ATM, Contactless, In-App, Online, POS |
| device_type | str | str | 8 | 0 | 0 | ATM Machine, Android Phone, Mac, POS Terminal, Smart Watch, Tablet, Windows PC, iPhone |
| is_foreign_transaction | bool | bool | 2 | 0 | 0 | False, True |
| is_new_merchant | bool | bool | 2 | 0 | 0 | False, True |
| used_vpn | bool | bool | 2 | 0 | 0 | False, True |
| ip_country_mismatch | bool | bool | 2 | 0 | 0 | False, True |
| billing_shipping_mismatch | bool | bool | 2 | 0 | 0 | False, True |
| is_ai_generated_scam_attempt | bool | bool | 2 | 0 | 0 | False, True |
| is_fraud | float64 | không có | 2 | 0 | không áp dụng | [0, 1] |

## Giao ước sử dụng

- 13 biến số, 5 biến danh mục và 6 boolean. `id` và `is_fraud` không thuộc 24 đầu vào mô hình.
- Nhãn hiện được pandas đọc thành float nhưng chỉ có 0/1. Chỉ ép sang integer sau khi kiểm tra nhãn không thiếu và đúng miền.
- Boolean chuyển False/True sang 0/1. Không áp thứ tự số cho các danh mục chuỗi.
- Dữ liệu hiện tại không có missing. Nếu cần imputation/scaling/encoding khi chạy lại, fit riêng trên fold train, sau đó transform validation/test. Không fit trên toàn train trước CV.
- Với one-hot, xử lý unknown bằng ignore. Với native categorical, lưu bộ mức học từ fold train và cách xử lý unknown/missing tương ứng estimator.
- Không tự bỏ giá trị lớn hoặc sửa dữ liệu gốc. Các biến đổi được thử trong feature pipeline có version và đánh giá bằng cùng folds.
- `day_of_week` giữ mã 0–6 cho đến khi có ánh xạ chính thức. Không giả định múi giờ cho `time_of_day_hour`.
- CSV không có customer_id, card_id, merchant_id hay timestamp giao dịch đầy đủ. Không dựng lịch sử khách hàng/merchant hoặc suy diễn thứ tự thời gian chỉ từ ID.
- Cần xác nhận nguồn và thời điểm quan sát của score, số dư, cờ nghi vấn AI và các biến lịch sử để đánh giá leakage nghiệp vụ.

Báo cáo kết quả và kiểm tra chất lượng: [eda_report.md](eda_report.md). Toàn bộ phép tính có thể chạy lại trong [notebook EDA](../notebooks/01_eda.ipynb).
