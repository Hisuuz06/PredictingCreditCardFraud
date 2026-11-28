# Báo cáo tham số v4

## 1. Chọn bộ feature cho từng mô hình

### 1.1. Logistic Regression — feature `v2`

Với `params_v4` (`C=1.0`), OOF AUC của feature `v2` là **0.941931**, nhỉnh hơn feature `v1` (**0.941900**) khoảng **0.000031**. Điểm public Kaggle ở `params_v1`, cùng mức `C=1.0`, cũng chỉ tăng nhẹ từ **0.94294** lên **0.94302** khi dùng feature `v2`. Chọn feature `v2` và giữ `C=1.0` vì thay đổi `C` trong khoảng đã thử hầu như không làm đổi OOF AUC.

### 1.2. CatBoost — feature `v1` + `params_v4`

| Bộ tham số | `depth` | OOF AUC feature `v1` | Kaggle public feature `v1` |
|---|---:|---:|---:|
| `params_v1` | 6 | 0.945195 | 0.94577 |
| `params_v3` | 5 | 0.945528 | 0.94608 |
| `params_v4` | 4 | **0.945617** | **0.94624** |

`params_v4` giảm `depth` từ **6 xuống 4** so với `params_v1` và từ **5 xuống 4** so với `params_v3`. Trên feature `v1`, điểm Kaggle tăng lần lượt **0.00047** và **0.00016** so với hai mốc này. Với `params_v4`, feature `v1` có OOF AUC cao hơn feature `v2` (**0.945319**).

### 1.3. LightGBM — feature `v1` + `params_v4`

| Bộ tham số | `num_leaves` | OOF AUC feature `v1` | Kaggle public feature `v1` |
|---|---:|---:|---:|
| `params_v1` | 31 | 0.943581 | 0.94464 |
| `params_v3` | 15 | 0.945292 | — |
| `params_v4` | 7 | **0.945781** | **0.94617** |

`params_v4` giảm `num_leaves` từ **31 xuống 7** so với `params_v1` và từ **15 xuống 7** so với `params_v3`. Trên feature `v1`, OOF AUC tăng **0.000488** so với `params_v3` và điểm Kaggle tăng **0.00153** so với `params_v1`. Với `params_v4`, feature `v1` đạt OOF AUC cao hơn feature `v2` (**0.945320**).

### 1.4. XGBoost — feature `v2` + `params_v4`

| Bộ tham số | `max_depth` | OOF AUC feature `v2` | Kaggle public feature `v2` |
|---|---:|---:|---:|
| `params_v1` | 6 | 0.941119 | 0.94212 |
| `params_v3` | 5 | 0.943849 | 0.94438 |
| `params_v4` | 3 | **0.945576** | **0.94637** |

`params_v4` giảm `max_depth` từ **6 xuống 3** so với `params_v1` và từ **5 xuống 3** so với `params_v3`. Trên feature `v2`, Kaggle tăng lần lượt **0.00425** và **0.00199** so với hai mốc này. Cùng `params_v4`, chọn feature `v2` vì điểm Kaggle cao hơn feature `v1` (**0.94637** so với **0.94606**). Theo OOF AUC, feature `v1` nhỉnh hơn (**0.945703** so với **0.945576**).

## 2. Thay đổi tham số qua các phiên bản

| Mô hình | Tham số | `params_v1` | `params_v2` | `params_v3` | `params_v4` |
|---|---|---:|---:|---:|---:|
| Logistic Regression | `C` | 1.0 | 0.1 | 2.0 | 1.0 |
| CatBoost | `depth` | 6 | 7 | 5 | 4 |
| LightGBM | `num_leaves` | 31 | 63 | 15 | 7 |
| XGBoost | `max_depth` | 6 | 4 | 5 | 3 |

Các phiên bản được xếp theo thứ tự thử nghiệm. Từ `params_v2` sang `params_v3`, CatBoost và LightGBM giảm tham số xuống dưới mức gốc, còn XGBoost tăng `max_depth` từ 4 lên 5. Đến `params_v4`, cả ba mô hình cây đều dùng mức thấp nhất đã thử và Logistic Regression quay về `C=1.0`.

## 3. Hai mô hình đơn cho benchmark

Ưu tiên điểm public Kaggle. Dùng OOF AUC khi cấu hình chưa có điểm Kaggle. Cả hai ứng viên dưới đây đều đã có điểm Kaggle.

| Hạng | Mô hình | Feature | Bộ tham số | Kaggle public | OOF AUC |
|---|---|---|---|---:|---:|
| 1 | XGBoost | `v2` | `params_v4` | **0.94637** | 0.945576 |
| 2 | CatBoost | `v1` | `params_v4` | **0.94624** | 0.945617 |

Blend 50/50 cũ đạt **0.94629** trên Kaggle và là mốc đối chiếu cho benchmark.

### 3.1. Blend 50/50 với `params_v4`

Lấy trung bình xác suất của XGBoost feature `v2` và CatBoost feature `v1` theo từng `id`. Cả hai mô hình dùng `params_v4`. Hai bộ dự đoán OOF khớp ID, nhãn và fold trên toàn bộ 699.960 dòng.

| Cấu hình | OOF AUC | Kaggle public |
|---|---:|---:|
| Blend 50/50 cũ | 0.945752 | 0.94629 |
| Blend 50/50 `params_v4` | **0.945979** | **0.94659** |

Blend mới có điểm public Kaggle cao nhất đã ghi nhận, tăng **0.00030** so với blend cũ và cao hơn **0.00022** so với XGBoost, mô hình đơn dẫn đầu. Blend mới tăng OOF AUC **0.000227** so với blend cũ và **0.000362** so với CatBoost, mô hình có OOF AUC cao hơn trong cặp. File nộp có 299.984 dòng theo đúng thứ tự ID của mẫu Kaggle. [Tải file submission blend v4](../../../submissions/blend/submission_blend_xgboost_v2_params_v4_catboost_v1_params_v4.csv)

## 4. Quyết định cho lần chạy tham số tiếp theo

Giữ `params_v4` làm mốc trên từng feature đã chọn. Ở lần chạy sau, giữ cùng 5 fold và chỉ đổi tham số ghi trong bảng để kiểm tra giảm tiếp còn cải thiện hay điểm bắt đầu giảm.

| Mô hình | Feature dùng lần tới | Mốc `params_v4` | Mức thử tiếp |
|---|---|---|---|
| Logistic Regression | `v2` | `C=1.0` | Giữ `C=1.0` vì các mức đã thử cho điểm gần như nhau |
| CatBoost | `v1` | `depth=4` | Giảm xuống `3` |
| LightGBM | `v1` | `num_leaves=7` | Giảm xuống `5` |
| XGBoost | `v2` | `max_depth=3` | Giảm xuống `2` |

Số liệu đối chiếu lấy từ [báo cáo tuần 4](../week4_ml_report.md) và [báo cáo tham số gốc](param_report.md).
