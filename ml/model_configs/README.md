# Các phiên bản bộ tham số ML

[`params_v1`](params_v1.py) là bộ tham số gốc. [`params_v2`](params_v2.py) kế thừa bộ gốc và thay đổi đúng một tham số cho mỗi mô hình để đo tác động của từng thay đổi lên AUC.

| Mô hình | Tham số | `params_v1` | `params_v2` | Mục đích thử nghiệm |
| --- | --- | ---: | ---: | --- |
| CatBoost | `depth` | 6 | 7 | Kiểm tra xem cây sâu hơn có học được thêm tương tác hữu ích giữa các feature hay không. |
| LightGBM | `num_leaves` | 31 | 63 | Kiểm tra xem tăng số lá tối đa mỗi cây có giúp chia dữ liệu chi tiết hơn và cải thiện AUC hay không. |
| XGBoost | `max_depth` | 6 | 4 | Kiểm tra xem giới hạn độ sâu có giúp mô hình tổng quát tốt hơn trên fold validation hay không. |
| Logistic Regression | `C` | 1.0 | 0.1 | Tăng mức phạt L2 để hạn chế hệ số lớn và kiểm tra tác động lên AUC. |

## Cách đối chiếu

Với từng mô hình, so hai bộ tham số trên cùng feature `v1` và cùng 5 fold trong `validation/folds.csv`. Xem OOF AUC và AUC từng fold để đánh giá mức cải thiện và độ nhất quán. Các thay đổi trong `params_v2` là giả thuyết thử nghiệm, cần kết quả CV để chọn cấu hình.

Xem lệnh train và predict trong [Runbook ML](../RUNBOOK.md).

## Bộ tham số `params_v3`

| Mô hình | Tham số | `params_v1` | `params_v2` | `params_v3` | Cơ sở chọn |
|---|---|---:|---:|---:|---|
| CatBoost | `depth` | 6 | 7 | 5 | Tăng độ sâu làm giảm điểm Kaggle trên cả hai bộ feature, nên thử giảm so với v1. |
| LightGBM | `num_leaves` | 31 | 63 | 15 | Tăng số lá làm giảm điểm Kaggle trên cả hai bộ feature, nên thử giảm so với v1. |
| XGBoost | `max_depth` | 6 | 4 | 5 | Thử độ sâu trung gian giữa hai cấu hình đã chạy. |
| LR | `C` | 1.0 | 0.1 | 2.0 | Thử giảm mức phạt L2 xuống còn một nửa so với v1. |

So sánh theo từng bộ feature trên cùng 5 fold. `params_v3` là bộ tham số của trainer trong `ml/`. LR có spline chạy riêng với `run_lr_oof.py`.
