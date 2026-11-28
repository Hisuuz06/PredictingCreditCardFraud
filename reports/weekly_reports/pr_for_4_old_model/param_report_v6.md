# Báo cáo tham số v6

## 1. Kết quả trên các feature đã chọn

So sánh `params_v1`, `params_v4` và `params_v6` trên cùng 5 fold. Logistic Regression dùng feature `v2`, CatBoost và LightGBM dùng feature `v1`, XGBoost dùng feature `v2`. Dấu — biểu thị chỉ số chưa có kết quả ghi nhận.

|Mô hình |Feature|Bộ tham số |Mean CV AUC|Std CV AUC| OOF AUC|Kaggle public|
|--------|-------|-----------|----------:|---------:|-------:|------------:|
|LR      |`v2`   |`params_v1`|   0.941980|  0.003765|0.941931|      0.94302|
|LR      |`v2`   |`params_v4`|   0.941980|  0.003765|0.941931|            —|
|LR      |`v2`   |`params_v6`|          —|         —|       —|            —|
|CatBoost|`v1`   |`params_v1`|   0.945244|  0.003729|0.945195|      0.94577|
|CatBoost|`v1`   |`params_v4`|   0.945661|  0.003745|0.945617|      0.94624|
|CatBoost|`v1`   |`params_v6`|   0.944756|  0.003851|0.944705|            —|
|LightGBM|`v1`   |`params_v1`|   0.943630|  0.003926|0.943581|      0.94464|
|LightGBM|`v1`   |`params_v4`|   0.945829|  0.003912|0.945781|      0.94617|
|LightGBM|`v1`   |`params_v6`|   0.945282|  0.004043|0.945232|            —|
|XGBoost |`v2`   |`params_v1`|   0.941179|  0.003553|0.941119|      0.94212|
|XGBoost |`v2`   |`params_v4`|   0.945626|  0.003571|0.945576|      0.94637|
|XGBoost |`v2`   |`params_v6`|   0.944964|  0.003808|0.944912|            —|

Logistic Regression giữ nguyên `C=1.0` và dùng kết quả `params_v4` làm mốc đối chiếu. Bảng để trống các chỉ số của lần chạy riêng `params_v6` và điểm Kaggle chưa có dữ liệu.

## 2. Thay đổi từ `params_v4` sang `params_v6`

Chỉ giảm số vòng boosting từ 500 xuống 300. Giữ nguyên `learning_rate=0.05`, bộ feature, độ sâu hoặc số lá đã chốt và cùng 5 fold. Chênh lệch OOF AUC tính trước khi làm tròn.

|Mô hình |Feature|Tham số v4 → v6         |OOF AUC v4|OOF AUC v6|    Δ OOF|Fold cải thiện|
|--------|-------|------------------------|---------:|---------:|--------:|-------------:|
|CatBoost|`v1`   |`iterations` 500 → 300  |  0.945617|  0.944705|-0.000912|           0/5|
|LightGBM|`v1`   |`n_estimators` 500 → 300|  0.945781|  0.945232|-0.000549|           0/5|
|XGBoost |`v2`   |`n_estimators` 500 → 300|  0.945576|  0.944912|-0.000664|           0/5|

Cả ba mô hình cây giảm OOF AUC ở mức 300 vòng. CatBoost giảm nhiều nhất và LightGBM giảm ít nhất.

## 3. Quyết định sau lần thử

Giữ 500 vòng của `params_v4` cho CatBoost feature `v1`, LightGBM feature `v1` và XGBoost feature `v2` theo OOF AUC. Logistic Regression feature `v2` tiếp tục dùng `C=1.0`. Nếu thử theo chiều tăng đã đề xuất, bắt đầu với XGBoost feature `v2` ở 750 vòng, giữ nguyên các tham số khác và so với mốc OOF AUC 0.945576.

Nguồn đối chiếu. [Báo cáo tham số v5](param_report_v5.md) và [báo cáo tuần 4](../week4_ml_report.md).
