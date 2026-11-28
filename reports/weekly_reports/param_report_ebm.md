# Báo cáo tối ưu tương tác EBM

## 1. Thiết kế thử nghiệm

Chạy EBM trên feature `v1` và cùng 5 fold trong `validation/folds.csv`. Chỉ thay đổi số tương tác cặp được chọn tự động. Các lượt chạy giữ `outer_bags=4`, `max_rounds=3000`, `random_state=42` và `n_jobs=4`.

## 2. Kết quả

Dấu — biểu thị cấu hình chưa có điểm Kaggle ghi nhận. Chênh lệch OOF AUC trong phần nhận xét dùng 5 tương tác làm mốc và được tính trước khi làm tròn.

|Mô hình |Feature|Tham số       |Mean CV AUC|Std CV AUC| OOF AUC|Kaggle Score|
|--------|-------|--------------|----------:|---------:|-------:|-----------:|
|EBM     |`v1`   |`params_v1`   |   0.947797|  0.003293|0.947770|           —|
|EBM     |`v1`   |`params_final`|   0.948228|  0.003291|0.948197|     0.94850|
|EBM     |`v1`   |`params_v3`*  |   0.948233|  0.003295|0.948201|           —|
|EBM     |`v1`   |`params_v2`*  |   0.948160|  0.003339|0.948128|           —|
|EBM     |`v1`   |`params_v3`*  |   0.948124|  0.003386|0.948092|           —|

Số tương tác theo từng dòng là 0 (`params_v1`), 5 (`params_final`), 7 (`params_v3`*), 10 (`params_v2`*) và 15 (`params_v3`*). Dấu * chỉ các cấu hình lịch sử. Kết quả 7, 10 và 15 tương tác nằm lần lượt trong các lượt chạy `ml_feature_v1_params_v3_ebm_interactions_7`, `ml_feature_v1_params_v2_ebm_interactions_10` và `ml_feature_v1_params_v3_ebm_interactions_15`.

## 3. Nhận xét và quyết định

- Tăng từ **0 lên 5** tương tác nâng OOF AUC từ **0.947770** lên **0.948197** (+0.000428) và cải thiện ở **5/5 fold**.
- Tăng từ **5 lên 7** đưa OOF AUC lên **0.948201**, chỉ tăng khoảng **0.0000034** và cải thiện ở **3/5 fold**. Hai mức gần như ngang nhau theo OOF.
- Các mức **10** và **15** đều có OOF AUC thấp hơn mốc 5, lần lượt **0.000070** và **0.000105**, với số fold cải thiện tương ứng là **2/5** và **1/5**.

**Giữ `interactions=5` trong `params_final`.** Mức 7 cho OOF AUC cao nhất trong các mức đã thử, còn mức 5 dùng ít cặp hơn và đã có điểm Kaggle Public **0.94850**. [Kết quả EBM trong báo cáo tuần 4](week4_ml_report.md#6-kết-quả-ebm)

## 4. Thử độ phân giải của tương tác

Giữ `interactions=5`, feature `v1`, cùng 5 fold và các thiết lập huấn luyện khác. Dùng mức mặc định 64 của InterpretML 0.7.8 làm mốc.

|Bộ tham số    |Bins|Mean CV AUC|Std CV AUC| OOF AUC|Δ OOF so với 64|Fold cải thiện|
|--------------|---:|----------:|---------:|-------:|--------------:|-------------:|
|`params_v2`   |  32|   0.948128|  0.003313|0.948103|      -0.000095|           0/5|
|`params_final`|  64|   0.948228|  0.003291|0.948197|            Mốc|             —|
|`params_v3`   | 128|   0.948190|  0.003255|0.948166|      -0.000031|           1/5|

**Chốt `max_interaction_bins=64` trong `params_final` làm mốc cho các lần thử tiếp theo.** Mức 32 giảm OOF AUC **0.000095**, còn mức 128 giảm **0.000031** so với 64. Chênh lệch tính trước khi làm tròn. Hai lượt thử mới chưa có điểm Kaggle ghi nhận.
