# EDA và báo cáo chất lượng dữ liệu

Phân tích toàn bộ CSV hiện có, không lấy mẫu để tính bảng hoặc biểu đồ. Toàn bộ phép tính nằm trong [notebook EDA](../notebooks/01_eda.ipynb).
Không huấn luyện lại mô hình, không sử dụng nhãn test và không sửa dữ liệu gốc.

## 1. Tổng quan

- Train: **699,960 dòng × 26 cột**. Test: **299,984 dòng × 25 cột**.
- Đầu vào: **13 biến số, 5 danh mục, 6 boolean**. `id` chỉ để ghép dữ liệu, `is_fraud` là target.
- Gian lận: **11,689/699,960 = 1.6700%**.
- Dự đoán toàn bộ là hợp lệ vẫn có Accuracy **98.3300%**. Vì vậy Accuracy đơn lẻ không đủ để đánh giá.
- ROC AUC là chỉ số chính theo kế hoạch. Mốc xếp hạng ngẫu nhiên là 0,5; tỷ lệ dương 1.6700% là mốc tham chiếu PR của xếp hạng ngẫu nhiên, không phải kết quả đo của một mô hình.

![Phân bố nhãn](figures/eda_01_target_balance.png)

## 2. Chất lượng và schema

Đã chạy **56 kiểm tra**, có **0 kiểm tra cần xem lại**.
Kiểm tra bao gồm missing, ID, trùng toàn dòng, trùng đặc trưng khi bỏ ID/nhãn, nhãn mâu thuẫn trên cùng đặc trưng, trùng đặc trưng train/test, số hữu hạn, miền boolean/giờ/ngày/số đếm và fold mapping.
Số dòng trùng được đếm là bản sao dư sau dòng đầu; overlap train/test được xác nhận bằng phép ghép trên toàn bộ 24 đặc trưng, hash chỉ dùng lọc ứng viên.

Không phát hiện vi phạm trong các kiểm tra đã chạy. Điều này không chứng minh dữ liệu không có leakage hoặc lỗi nghiệp vụ.

Danh sách cột và các định nghĩa cần xác nhận được ghi trong [data dictionary](data_dictionary.md). Chi tiết 56 kiểm tra được hiển thị trực tiếp trong notebook.

## 3. Phân phối biến số và liên hệ với nhãn

Số tiền và số dư được hiển thị bằng log1p để quan sát đầy đủ phần đuôi. Các khoảng P5–P95 trong boxplot chỉ là lựa chọn hiển thị; dữ liệu ngoài khoảng vẫn được giữ nguyên.
Thống kê từng biến và so sánh trung bình/trung vị theo nhãn được hiển thị trực tiếp trong notebook.

![Phân phối biến số](figures/eda_02_numeric_train_test.png)

![Biến số theo nhãn](figures/eda_03_numeric_by_target.png)

Các biến số/boolean có |Spearman với nhãn| cao nhất:

| feature | spearman_with_target | absolute_spearman |
| --- | --- | --- |
| cvv_retry_count | 0.19362 | 0.19362 |
| ip_country_mismatch | 0.148284 | 0.148284 |
| is_foreign_transaction | 0.112832 | 0.112832 |
| merchant_risk_score | 0.110503 | 0.110503 |
| is_new_merchant | 0.101412 | 0.101412 |
| billing_shipping_mismatch | 0.101115 | 0.101115 |
| velocity_score | 0.093587 | 0.093587 |
| used_vpn | 0.0712348 | 0.0712348 |

Spearman chỉ mô tả liên hệ đơn biến theo thứ hạng. Đây không phải feature importance của mô hình, không chứng minh quan hệ nhân quả và không đo được toàn bộ liên hệ phi tuyến/tương tác. Không chọn hoặc loại feature chỉ từ bảng này.

![Tương quan Spearman](figures/eda_05_spearman_correlation.png)

## 4. Danh mục, boolean và thời gian

Các nhóm có tỷ lệ gian lận cao nhất trong phân tích mô tả:

| feature | value | n | fraud_count | fraud_rate | ci95_low | ci95_high |
| --- | --- | --- | --- | --- | --- | --- |
| ip_country_mismatch | True | 11312 | 1866 | 0.164958 | 0.158232 | 0.171911 |
| is_ai_generated_scam_attempt | True | 2299 | 350 | 0.15224 | 0.138136 | 0.167505 |
| billing_shipping_mismatch | True | 9054 | 1176 | 0.129887 | 0.123119 | 0.136969 |
| is_foreign_transaction | True | 12098 | 1521 | 0.125723 | 0.119934 | 0.13175 |
| merchant_category | Gift Cards | 9456 | 690 | 0.0729695 | 0.067899 | 0.0783869 |
| used_vpn | True | 23665 | 1550 | 0.0654976 | 0.0624155 | 0.0687207 |
| merchant_category | Crypto Exchange | 5285 | 345 | 0.0652791 | 0.0589301 | 0.0722596 |
| auth_method | No Authentication | 67060 | 4322 | 0.0644497 | 0.0626161 | 0.0663333 |

Các cột rate/CI ở bảng dùng tỷ lệ 0–1. Mỗi nhóm đều có số bản ghi và số gian lận đi kèm.
Wilson 95% là khoảng mô tả riêng từng nhóm, giả định các dòng độc lập; không điều chỉnh so sánh nhiều nhóm. Những nhóm được chọn sau khi xem toàn train cần được xác nhận lại bằng CV khi dùng để thiết kế feature. Các nhóm giữa nhiều cột có thể chồng lặp và không cộng số gian lận giữa các nhóm.

![Tỷ lệ theo danh mục](figures/eda_04_categorical_fraud_rates.png)

![Tỷ lệ theo giờ và mã ngày](figures/eda_07_temporal_fraud_rates.png)

Không biết mã 0 tương ứng thứ nào và không có timestamp đầy đủ. Phân tích giờ/ngày không đủ để kết luận xu hướng theo thời gian. Notebook chỉ kiểm tra nhãn theo 10 khoảng ID; ID không được coi là timestamp hoặc feature.

## 5. Khác biệt train/test

Với biến số dùng KS D: chênh lệch lớn nhất giữa hai hàm phân phối tích lũy thực nghiệm. Với danh mục/boolean dùng TVD = 0,5 × tổng chênh lệch tuyệt đối tần suất tương đối. Hai thước đo thuộc [0,1], nhưng không dùng để xếp hạng chung giữa hai loại biến. Không diễn giải p-value trên tập rất lớn hoặc áp ngưỡng đạt/rớt tùy ý.

Biến số khác biệt nhiều nhất:

| feature | distance | test_outside_train_range |
| --- | --- | --- |
| day_of_week | 0.00382516 | 0 |
| card_age_months | 0.0026638 | 1 |
| merchant_risk_score | 0.00215235 | 0 |
| distance_from_home_km | 0.00196906 | 1 |
| account_balance_usd | 0.00185763 | 1 |

Danh mục/boolean khác biệt nhiều nhất:

| feature | distance | unseen_test_values | unseen_test_rows |
| --- | --- | --- | --- |
| auth_method | 0.00231049 |  | 0 |
| merchant_category | 0.00230814 |  | 0 |
| channel | 0.0021427 |  | 0 |
| device_type | 0.0015489 |  | 0 |
| card_type | 0.00112809 |  | 0 |

Tổng số ô danh mục/boolean thuộc mức chưa gặp trong train: **0**.
KS D lớn nhất **0.003825**; TVD lớn nhất **0.002310**. Đây là khác biệt quan sát trên đầu vào, không xác nhận nhãn hoặc hiệu năng test giống train. Giá trị test ngoài min/max train là quan sát cần xem xét, không tự động là dữ liệu lỗi.

![So sánh train/test](figures/eda_06_train_test_shift.png)

## 6. Validation và giới hạn kiểm tra leakage

| fold | n | fraud_count | fraud_rate |
| --- | --- | --- | --- |
| 0 | 139992 | 2337 | 0.0166938 |
| 1 | 139992 | 2338 | 0.016701 |
| 2 | 139992 | 2338 | 0.016701 |
| 3 | 139992 | 2338 | 0.016701 |
| 4 | 139992 | 2338 | 0.016701 |

- Dùng chung `validation/folds.csv`; không tự chia lại fold cho từng mô hình.
- CSV không có customer_id/card_id/merchant_id hoặc timestamp đầy đủ. Chưa kiểm chứng được tính độc lập giữa các dòng hay độ phù hợp của Group/Time split.
- Cần xác nhận `merchant_risk_score`, `velocity_score`, `account_balance_usd`, `is_ai_generated_scam_attempt` và các thống kê lịch sử có sẵn tại thời điểm dự đoán, không được tính từ nhãn hậu kiểm.
- EDA dùng toàn train để mô tả; nếu chuyển phát hiện thành lựa chọn feature/hyperparameter, phải đánh giá trên cùng folds và thận trọng với việc thích nghi nhiều lần theo validation. Khi cần ước lượng không thiên lệch sau nhiều vòng chọn, dùng holdout độc lập/nested CV.
- Test chỉ được dùng để xem schema/phân phối. Không fit scaler, imputer, encoder hoặc thống kê theo nhóm trên test.

## 7. Bàn giao cho ML/DL

1. Giữ đủ 24 feature gốc làm mốc so sánh; loại `id` và target khỏi đầu vào.
2. Thử log1p cho các biến lệch phải như số tiền/số dư; xác nhận hiệu quả bằng CV trước khi thay đổi version mặc định.
3. Với MLP, chuẩn hóa numeric và mã hóa categorical trong fold train. Với boosting, bảo toàn categorical và thử cách biểu diễn giờ/ngày có lý do.
4. Không tự động cắt outlier, oversampling hoặc bật class weight chỉ từ EDA. So sánh các phương án trên cùng folds; nếu oversampling thì chỉ thực hiện trong fold train.
5. Theo dõi ROC AUC, thêm PR AUC/Average Precision và phân tích precision/recall khi chọn ngưỡng. Ghi rõ cách tính PR AUC/AP nếu báo cáo.
6. Xác minh định nghĩa còn thiếu trong data dictionary; các giả thuyết ở đây chưa phải cải thiện mô hình đã được chứng minh.

## 8. Chạy lại

Từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Sau đó mở `notebooks/01_eda.ipynb`, chọn Python của `.venv` và **Run All**. Notebook chứa toàn bộ phép tính và tạo lại 7 hình PNG trong `reports/figures/`. Không cần huấn luyện mô hình.
