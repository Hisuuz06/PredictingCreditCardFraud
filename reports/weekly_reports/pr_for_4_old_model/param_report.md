# Ảnh hưởng của siêu tham số đến kết quả ML

Mỗi mô hình thay đổi một siêu tham số, giữ nguyên bộ feature và dùng chung 5 fold. Các mức tăng, giảm dưới đây tính theo OOF AUC gốc trước khi làm tròn, trình bày theo thứ tự feature `v1` và `v2`. Mốc so sánh là `params_v1`, trừ khi có nêu mốc khác. [Bảng kết quả tuần 4](../week4_ml_report.md#2-kết-quả-cv-và-oof)

## 1. Logistic Regression

### 1.1. `C`

| Bộ tham số | `C` | OOF AUC feature `v1` | OOF AUC feature `v2` | Kaggle feature `v1` | Kaggle feature `v2` |
|---|---:|---:|---:|---:|---:|
| `params_v1` | 1.0 | 0.941900 | 0.941931 | 0.94294 | 0.94302 |
| `params_v2` | 0.1 | 0.941901 | 0.941933 | 0.94294 | 0.94302 |
| `params_v3` | 2.0 | 0.941900 | 0.941930 | — | — |
| `params_v4` | 1.0 | 0.941900 | 0.941931 | — | — |

- **Giảm `C` từ 1.0 xuống 0.1** làm OOF AUC tăng khoảng 0.000002 trên cả hai bộ feature. Điểm Kaggle giữ nguyên ở mức 0.94294 trên `v1` và 0.94302 trên `v2`.
- **Tăng `C` từ 1.0 lên 2.0** làm OOF AUC giảm khoảng 0.0000001 trên mỗi bộ feature.

Trong khoảng đã thử, thay đổi `C` hầu như không ảnh hưởng đến OOF AUC.

## 2. CatBoost

### 2.1. `depth`

| Bộ tham số | `depth` | OOF AUC feature `v1` | OOF AUC feature `v2` | Kaggle feature `v1` | Kaggle feature `v2` |
|---|---:|---:|---:|---:|---:|
| `params_v1` | 6 | 0.945195 | 0.944841 | 0.94577 | 0.94561 |
| `params_v2` | 7 | 0.944451 | 0.943768 | 0.94449 | 0.94498 |
| `params_v3` | 5 | 0.945528 | 0.945200 | 0.94608 | — |
| `params_v4` | 4 | 0.945617 | 0.945319 | 0.94624 | — |

- **Tăng `depth` từ 6 lên 7** làm OOF AUC giảm lần lượt 0.000744 và 0.001073. Điểm Kaggle cũng giảm 0.00128 và 0.00063.
- **Giảm `depth` từ 6 xuống 5** làm OOF AUC tăng lần lượt 0.000333 và 0.000359. Trên feature `v1`, điểm public Kaggle tăng từ 0.94577 lên 0.94608.
- **Giảm tiếp `depth` từ 5 xuống 4** cho OOF AUC cao nhất trên cả hai bộ feature. Điểm public Kaggle trên feature `v1` tăng thêm 0.00016, lên 0.94624.

## 3. LightGBM

### 3.1. `num_leaves`

| Bộ tham số | `num_leaves` | OOF AUC feature `v1` | OOF AUC feature `v2` | Kaggle feature `v1` | Kaggle feature `v2` |
|---|---:|---:|---:|---:|---:|
| `params_v1` | 31 | 0.943581 | 0.943461 | 0.94464 | 0.94511 |
| `params_v2` | 63 | 0.940692 | 0.940194 | 0.94261 | 0.94319 |
| `params_v3` | 15 | 0.945292 | 0.945037 | — | — |
| `params_v4` | 7 | 0.945781 | 0.945320 | 0.94617 | — |

- **Tăng `num_leaves` từ 31 lên 63** làm OOF AUC giảm lần lượt 0.002889 và 0.003267. Điểm Kaggle cũng giảm 0.00203 và 0.00192.
- **Giảm `num_leaves` từ 31 xuống 15** làm OOF AUC tăng lần lượt 0.001712 và 0.001576, với AUC tăng ở cả 5 fold trên mỗi bộ feature.

- **Giảm tiếp `num_leaves` từ 15 xuống 7** cải thiện OOF AUC trên cả hai bộ feature. Trên feature `v1`, điểm public Kaggle đạt 0.94617, tăng 0.00153 so với `params_v1` (`num_leaves=31`).

## 4. XGBoost

### 4.1. `max_depth`

| Bộ tham số | `max_depth` | OOF AUC feature `v1` | OOF AUC feature `v2` | Kaggle feature `v1` | Kaggle feature `v2` |
|---|---:|---:|---:|---:|---:|
| `params_v1` | 6 | 0.941162 | 0.941119 | 0.94082 | 0.94212 |
| `params_v2` | 4 | 0.945414 | 0.945170 | 0.94528 | 0.94603 |
| `params_v3` | 5 | 0.943988 | 0.943849 | — | 0.94438 |
| `params_v4` | 3 | 0.945703 | 0.945576 | 0.94606 | 0.94637 |

- **Giảm `max_depth` từ 6 xuống 5** làm OOF AUC tăng lần lượt 0.002826 và 0.002731. **Giảm từ 6 xuống 4** cho mức tăng lớn hơn, lần lượt 0.004251 và 0.004051. Điểm Kaggle khi giảm từ 6 xuống 4 tăng 0.00446 và 0.00391.
- **Tăng `max_depth` từ 4 lên 5** làm OOF AUC giảm lần lượt 0.001426 và 0.001321. Điểm public Kaggle trên feature `v2` giảm từ 0.94603 xuống 0.94438.
- **Giảm `max_depth` từ 4 xuống 3** cho OOF AUC cao nhất trên cả hai bộ feature. Điểm public Kaggle trên feature `v1` tăng từ 0.94528 lên 0.94606 (+0.00078), còn trên feature `v2` tăng từ 0.94603 lên 0.94637 (+0.00034).

Dấu — biểu thị cấu hình chưa có điểm Kaggle trong báo cáo. Điểm public Kaggle của CatBoost `params_v3`, CatBoost `params_v4` và LightGBM `params_v4` được ghi nhận cho feature `v1`. Điểm XGBoost được ghi nhận cho feature `v2` với `params_v3` và cho cả hai bộ feature với `params_v4`.

## 5. Thử nghiệm `params_v4`

Dùng cùng 5 fold và đối chiếu OOF AUC trên từng bộ feature. Với các mô hình cây, so điểm ở mức mới với mức có OOF AUC cao nhất đã thử để xem giảm tiếp có cải thiện AUC hay AUC bắt đầu giảm.

| Mô hình | Tham số | Mốc đối chiếu | Mức trong `params_v4` |
|---|---|---|---:|
| Logistic Regression | `C` | `params_v1` (1.0) | 1.0 |
| CatBoost | `depth` | `params_v3` (5) | 4 |
| LightGBM | `num_leaves` | `params_v3` (15) | 7 |
| XGBoost | `max_depth` | `params_v2` (4) | 3 |

Giữ `C=1.0` cho Logistic Regression vì OOF AUC gần như giữ nguyên ở các mức đã thử.

| Mô hình | Bộ tham số đối chiếu | Δ OOF feature `v1` | Fold cải thiện | Δ OOF feature `v2` | Fold cải thiện |
|---|---|---:|---:|---:|---:|
| LR | `params_v1` | 0.000000 | 0/5 | 0.000000 | 0/5 |
| CatBoost | `params_v3` | +0.000089 | 3/5 | +0.000119 | 3/5 |
| LightGBM | `params_v3` | +0.000488 | 5/5 | +0.000283 | 4/5 |
| XGBoost | `params_v2` | +0.000289 | 5/5 | +0.000406 | 5/5 |

Giảm tiếp tham số của cả ba mô hình cây vẫn làm OOF AUC tăng trên hai bộ feature. LightGBM tăng nhiều nhất trong lần chạy này. Logistic Regression giữ nguyên `C=1.0` và cho OOF AUC trùng với `params_v1`.
