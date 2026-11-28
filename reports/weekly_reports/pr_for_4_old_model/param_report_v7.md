# Báo cáo tham số v7

## 1. Kết quả trên các feature đã chọn

CatBoost và LightGBM dùng feature `v1`. XGBoost dùng feature `v2`. Bảng giữ `params_v1` làm mốc lịch sử. Dấu — biểu thị điểm Kaggle chưa được ghi nhận.

|Mô hình |Feature|Bộ tham số |Mean CV AUC|Std CV AUC| OOF AUC|Kaggle public|
|--------|-------|-----------|----------:|---------:|-------:|------------:|
|CatBoost|`v1`   |`params_v1`|   0.945244|  0.003729|0.945195|      0.94577|
|CatBoost|`v1`   |`params_v4`|   0.945661|  0.003745|0.945617|      0.94624|
|CatBoost|`v1`   |`params_v6`|   0.944756|  0.003851|0.944705|            —|
|CatBoost|`v1`   |`params_v7`|   0.945877|  0.003736|0.945828|            —|
|LightGBM|`v1`   |`params_v1`|   0.943630|  0.003926|0.943581|      0.94464|
|LightGBM|`v1`   |`params_v4`|   0.945829|  0.003912|0.945781|      0.94617|
|LightGBM|`v1`   |`params_v6`|   0.945282|  0.004043|0.945232|            —|
|LightGBM|`v1`   |`params_v7`|   0.946053|  0.003783|0.946003|            —|
|XGBoost |`v2`   |`params_v1`|   0.941179|  0.003553|0.941119|      0.94212|
|XGBoost |`v2`   |`params_v4`|   0.945626|  0.003571|0.945576|      0.94637|
|XGBoost |`v2`   |`params_v6`|   0.944964|  0.003808|0.944912|            —|
|XGBoost |`v2`   |`params_v7`|   0.945763|  0.003421|0.945717|            —|

Logistic Regression giữ feature `v2` và `C=1.0`. Kết quả đối chiếu của `params_v4` là OOF AUC 0.941931.

## 2. So sánh số vòng boosting

Ba mức 300, 500 và 750 lần lượt tương ứng với `params_v6`, `params_v4` và `params_v7`. Các lần chạy dùng cùng 5 fold, cùng feature và `learning_rate=0.05`. Cột fold đếm số fold có AUC tăng khi chuyển từ 500 lên 750 vòng. Chênh lệch OOF AUC tính trước khi làm tròn.

|Mô hình |Feature|Tham số                | OOF 300| OOF 500| OOF 750|Δ OOF 750–500|Fold cải thiện|
|--------|-------|-----------------------|-------:|-------:|-------:|------------:|-------------:|
|CatBoost|`v1`   |`iterations`           |0.944705|0.945617|0.945828|    +0.000211|           4/5|
|LightGBM|`v1`   |`n_estimators`         |0.945232|0.945781|0.946003|    +0.000222|           4/5|
|XGBoost |`v2`   |`n_estimators`         |0.944912|0.945576|0.945717|    +0.000141|           4/5|

## 3. Kết luận theo OOF AUC

Cả ba mô hình đều đạt OOF AUC cao nhất ở mức 750 trong ba mức đã thử. LightGBM feature `v1` dẫn đầu với **0.946003**. Mức 750 là ứng viên ưu tiên theo OOF AUC. Điểm public Kaggle của `params_v7` còn chờ đối chiếu.

Nguồn đối chiếu từ các lần chạy trước. [Báo cáo tham số v6](param_report_v6.md) và [báo cáo tuần 4](../week4_ml_report.md).

## 4. Quyết định và kết quả blend

Lấy `params_v7` (750 vòng boosting) làm mốc cho ba mô hình cây trong `params_final`. Logistic Regression feature `v2` giữ `C=1.0`. Chọn LightGBM và CatBoost feature `v1` vì đây là hai mô hình đơn có OOF AUC cao nhất trong v7. Blend lấy trung bình xác suất 50/50 theo từng `id` trên 699,960 dòng OOF có cùng nhãn và fold.

| Cấu hình | OOF AUC | Kaggle public |
|---|---:|---:|
| LightGBM `v1 + params_v7` | 0.946003 | — |
| CatBoost `v1 + params_v7` | 0.945828 | — |
| Blend 50/50 v4 | 0.945979 | 0.94659 |
| Blend 50/50 v7 (LightGBM + CatBoost) | **0.946340** | 0.94658 |
| Blend 50/50 v7 (XGBoost + CatBoost) | 0.946217 | **0.94673** |

Blend LightGBM + CatBoost dẫn đầu theo OOF AUC trên 5 fold, hơn blend XGBoost + CatBoost **0.000123**. Trên Kaggle Public, blend XGBoost + CatBoost dẫn đầu với **0.94673**, hơn blend LightGBM + CatBoost **0.00015** và hơn blend v4 **0.00014**. Hai chỉ số được tính trên các tập dữ liệu khác nhau nên thứ hạng có thể đảo.

File submission có 299,984 dòng theo thứ tự ID của mẫu Kaggle. [File submission blend v7](../../../submissions/blend/submission_blend_lightgbm_v1_params_v7_catboost_v1_params_v7.csv)

Blend XGBoost feature `v2` và CatBoost feature `v1` dùng `params_v7`, lấy trung bình xác suất theo từng `id`. Đã đối chiếu ID, nhãn và fold trên 699.960 dòng OOF. [File submission XGBoost + CatBoost v7](../../../submissions/blend/submission_blend_xgboost_v2_params_v7_catboost_v1_params_v7.csv)
