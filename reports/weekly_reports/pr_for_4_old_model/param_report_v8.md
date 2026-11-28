# Báo cáo tham số v8

## 1. Kết quả trên các feature đã chọn

CatBoost và LightGBM dùng feature `v1`. XGBoost dùng feature `v2`. Bảng giữ `params_v1` làm mốc lịch sử. Dấu — biểu thị điểm Kaggle chưa được ghi nhận.

|Mô hình |Feature|Bộ tham số |Mean CV AUC|Std CV AUC| OOF AUC|Kaggle public|
|--------|-------|-----------|----------:|---------:|-------:|------------:|
|CatBoost|`v1`   |`params_v1`|   0.945244|  0.003729|0.945195|      0.94577|
|CatBoost|`v1`   |`params_v4`|   0.945661|  0.003745|0.945617|      0.94624|
|CatBoost|`v1`   |`params_v6`|   0.944756|  0.003851|0.944705|            —|
|CatBoost|`v1`   |`params_v7`|   0.945877|  0.003736|0.945828|            —|
|CatBoost|`v1`   |`params_v8`|   0.945825|  0.003749|0.945779|            —|
|LightGBM|`v1`   |`params_v1`|   0.943630|  0.003926|0.943581|      0.94464|
|LightGBM|`v1`   |`params_v4`|   0.945829|  0.003912|0.945781|      0.94617|
|LightGBM|`v1`   |`params_v6`|   0.945282|  0.004043|0.945232|            —|
|LightGBM|`v1`   |`params_v7`|   0.946053|  0.003783|0.946003|            —|
|LightGBM|`v1`   |`params_v8`|   0.945961|  0.003808|0.945912|            —|
|XGBoost |`v2`   |`params_v1`|   0.941179|  0.003553|0.941119|      0.94212|
|XGBoost |`v2`   |`params_v4`|   0.945626|  0.003571|0.945576|      0.94637|
|XGBoost |`v2`   |`params_v6`|   0.944964|  0.003808|0.944912|            —|
|XGBoost |`v2`   |`params_v7`|   0.945763|  0.003421|0.945717|            —|
|XGBoost |`v2`   |`params_v8`|   0.945640|  0.003272|0.945591|            —|

Logistic Regression giữ feature `v2` và `C=1.0`. OOF AUC đối chiếu từ `params_v4` là 0.941931.

## 2. So sánh số vòng boosting

Các mức 300, 500, 750 và 1.000 vòng tương ứng với `params_v6`, `params_v4`, `params_v7` và `params_v8`. Các lần chạy dùng cùng feature, cùng 5 fold và `learning_rate=0.05`. Chênh lệch OOF AUC được tính trước khi làm tròn. Cột fold đếm số fold có AUC tăng khi chuyển từ 750 lên 1.000 vòng.

|Mô hình |Feature|Tham số       | OOF 300| OOF 500| OOF 750|OOF 1000|Δ OOF 1000–750|Fold cải thiện|
|--------|-------|--------------|-------:|-------:|-------:|-------:|-------------:|-------------:|
|CatBoost|`v1`   |`iterations`  |0.944705|0.945617|0.945828|0.945779|     -0.000048|           1/5|
|LightGBM|`v1`   |`n_estimators`|0.945232|0.945781|0.946003|0.945912|     -0.000091|           1/5|
|XGBoost |`v2`   |`n_estimators`|0.944912|0.945576|0.945717|0.945591|     -0.000126|           1/5|

## 3. Kết luận theo OOF AUC

So với `params_v7` (750 vòng), `params_v8` (1.000 vòng) làm OOF AUC giảm ở cả ba mô hình trên cùng feature và 5 fold. CatBoost giảm ít nhất và XGBoost giảm nhiều nhất. Trong bốn mức đã thử, **750 vòng** cho OOF AUC cao nhất của từng mô hình. Giữ `params_v7` làm cấu hình ưu tiên theo OOF AUC. LightGBM feature `v1` dẫn đầu với **0.946003** ở 750 vòng và đạt **0.945912** ở 1.000 vòng. Điểm public Kaggle của `params_v8` chưa được ghi nhận.

Kết quả các lần chạy trước có trong [báo cáo tham số v7](param_report_v7.md) và [báo cáo tuần 4](../week4_ml_report.md).
