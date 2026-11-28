# Báo cáo tham số v5

## 1. Kết quả trên các feature đã chọn

So sánh `params_v1`, `params_v4` và `params_v5` trên cùng 5 fold. Logistic Regression dùng feature `v2`, CatBoost và LightGBM dùng feature `v1`, XGBoost dùng feature `v2`. Dấu — biểu thị chỉ số chưa có kết quả ghi nhận.

| Mô hình | Feature | Bộ tham số | Mean CV AUC | Std CV AUC | OOF AUC | Kaggle public |
|---|---|---|---:|---:|---:|---:|
| LR | `v2` | `params_v1` | 0.941980 | 0.003765 | 0.941931 | 0.94302 |
| LR | `v2` | `params_v4` | 0.941980 | 0.003765 | 0.941931 | — |
| LR | `v2` | `params_v5` | — | — | — | — |
| CatBoost | `v1` | `params_v1` | 0.945244 | 0.003729 | 0.945195 | 0.94577 |
| CatBoost | `v1` | `params_v4` | 0.945661 | 0.003745 | 0.945617 | 0.94624 |
| CatBoost | `v1` | `params_v5` | 0.945573 | 0.003730 | 0.945530 | — |
| LightGBM | `v1` | `params_v1` | 0.943630 | 0.003926 | 0.943581 | 0.94464 |
| LightGBM | `v1` | `params_v4` | 0.945829 | 0.003912 | 0.945781 | 0.94617 |
| LightGBM | `v1` | `params_v5` | 0.945804 | 0.003993 | 0.945755 | — |
| XGBoost | `v2` | `params_v1` | 0.941179 | 0.003553 | 0.941119 | 0.94212 |
| XGBoost | `v2` | `params_v4` | 0.945626 | 0.003571 | 0.945576 | 0.94637 |
| XGBoost | `v2` | `params_v5` | 0.945235 | 0.003619 | 0.945184 | — |

## 2. Thay đổi từ `params_v4` sang `params_v5`

So sánh trên cùng bộ feature và cùng 5 fold. Chênh lệch OOF AUC tính trước khi làm tròn. Dấu — biểu thị điểm Kaggle chưa được ghi nhận.

| Mô hình | Feature | Tham số v4 → v5 | OOF AUC v4 | OOF AUC v5 | Δ OOF | Fold cải thiện | Kaggle public v5 |
|---|---|---|---:|---:|---:|---:|---:|
| CatBoost | `v1` | `depth` 4 → 3 | 0.945617 | 0.945530 | -0.000087 | 0/5 | — |
| LightGBM | `v1` | `num_leaves` 7 → 5 | 0.945781 | 0.945755 | -0.000026 | 2/5 | — |
| XGBoost | `v2` | `max_depth` 3 → 2 | 0.945576 | 0.945184 | -0.000393 | 0/5 | — |

Giảm thêm độ phức tạp ở `params_v5` làm OOF AUC giảm ở cả ba cấu hình đã thử. LightGBM giảm ít nhất và XGBoost giảm nhiều nhất. Giữ `params_v4` làm mốc cho ba cấu hình này theo OOF AUC. Logistic Regression chưa có kết quả riêng cho `params_v5`.

Nguồn đối chiếu cho các phiên bản trước. [Báo cáo tuần 4](../week4_ml_report.md) và [báo cáo tham số v4](param_report_v4.md).

## 3. Quyết định cuối

Giữ `params_v4` cho cả bốn mô hình trên các bộ feature đã chốt.

| Mô hình | Feature | Bộ tham số | Giá trị giữ lại |
|---|---|---|---|
| Logistic Regression | `v2` | `params_v4` | `C=1.0` |
| CatBoost | `v1` | `params_v4` | `depth=4` |
| LightGBM | `v1` | `params_v4` | `num_leaves=7` |
| XGBoost | `v2` | `params_v4` | `max_depth=3` |

Cả ba mô hình cây đạt OOF AUC cao hơn với `params_v4` trên cùng 5 fold. Logistic Regression giữ `C=1.0` vì OOF AUC gần như không đổi ở các mức đã thử.
