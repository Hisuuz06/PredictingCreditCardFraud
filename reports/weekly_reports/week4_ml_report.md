# Báo cáo ML tuần 4

## 1. Thiết kế thử nghiệm

Chạy Logistic Regression, CatBoost, LightGBM và XGBoost với hai bộ feature `v1`, `v2` và bốn bộ tham số từ `params_v1` đến `params_v4`. 32 cấu hình này dùng chung 5 fold trong `validation/folds.csv`. Khi đánh giá tác động của tham số, giữ nguyên bộ feature và so các lần chạy của cùng mô hình.

| Mô hình | Tham số | `params_v1` | `params_v2` | `params_v3` | `params_v4` |
|---|---|---:|---:|---:|---:|
| LR | `C` | 1.0 | 0.1 | 2.0 | 1.0 |
| CatBoost | `depth` | 6 | 7 | 5 | 4 |
| LightGBM | `num_leaves` | 31 | 63 | 15 | 7 |
| XGBoost | `max_depth` | 6 | 4 | 5 | 3 |

Mỗi mô hình thay đổi một tham số. Giảm `C` làm tăng mức phạt L2. CatBoost và LightGBM thử tăng độ phức tạp, còn XGBoost thử giới hạn độ sâu. `params_v3` thử giảm độ sâu của CatBoost, giảm số lá của LightGBM, chọn độ sâu trung gian cho XGBoost và tăng `C` của LR. `params_v4` giữ `C=1.0` và giảm tiếp tham số của ba mô hình cây từ mức có OOF AUC tốt nhất đã thử. Xem [cấu hình và lý do thử nghiệm](../../ml/model_configs/README.md).

## 2. Kết quả CV và OOF

|Mô hình |Feature|Tham số    |Mean CV AUC|Std CV AUC| OOF AUC|Kaggle Score|
|--------|-------|-----------|----------:|---------:|-------:|-----------:|
|LR      |`v1`   |`params_v1`|   0.941944|  0.003736|0.941900|     0.94294|
|LR      |`v1`   |`params_v2`|   0.941946|  0.003734|0.941901|     0.94294|
|LR      |`v1`   |`params_v3`|   0.941944|  0.003736|0.941900|          —|
|LR      |`v1`   |`params_v4`|   0.941944|  0.003736|0.941900|          —|
|LR      |`v2`   |`params_v1`|   0.941980|  0.003765|0.941931|     0.94302|
|LR      |`v2`   |`params_v2`|   0.941982|  0.003763|0.941933|     0.94302|
|LR      |`v2`   |`params_v3`|   0.941980|  0.003765|0.941930|          —|
|LR      |`v2`   |`params_v4`|   0.941980|  0.003765|0.941931|          —|
|CatBoost|`v1`   |`params_v1`|   0.945244|  0.003729|0.945195|     0.94577|
|CatBoost|`v1`   |`params_v2`|   0.944497|  0.003757|0.944451|     0.94449|
|CatBoost|`v1`   |`params_v3`|   0.945581|  0.003815|0.945528|     0.94608|
|CatBoost|`v1`   |`params_v4`|   0.945661|  0.003745|0.945617|     0.94624|
|CatBoost|`v2`   |`params_v1`|   0.944888|  0.003855|0.944841|     0.94561|
|CatBoost|`v2`   |`params_v2`|   0.943816|  0.004003|0.943768|     0.94498|
|CatBoost|`v2`   |`params_v3`|   0.945248|  0.003722|0.945200|          —|
|CatBoost|`v2`   |`params_v4`|   0.945368|  0.003637|0.945319|          —|
|LightGBM|`v1`   |`params_v1`|   0.943630|  0.003926|0.943581|     0.94464|
|LightGBM|`v1`   |`params_v2`|   0.940765|  0.003819|0.940692|     0.94261|
|LightGBM|`v1`   |`params_v3`|   0.945347|  0.003750|0.945292|          —|
|LightGBM|`v1`   |`params_v4`|   0.945829|  0.003912|0.945781|     0.94617|
|LightGBM|`v2`   |`params_v1`|   0.943531|  0.003835|0.943461|     0.94511|
|LightGBM|`v2`   |`params_v2`|   0.940252|  0.003569|0.940194|     0.94319|
|LightGBM|`v2`   |`params_v3`|   0.945095|  0.003909|0.945037|          —|
|LightGBM|`v2`   |`params_v4`|   0.945377|  0.003789|0.945320|          —|
|XGBoost |`v1`   |`params_v1`|   0.941230|  0.004090|0.941162|     0.94082|
|XGBoost |`v1`   |`params_v2`|   0.945469|  0.003620|0.945414|     0.94528|
|XGBoost |`v1`   |`params_v3`|   0.944044|  0.003630|0.943988|          —|
|XGBoost |`v1`   |`params_v4`|   0.945760|  0.003704|0.945703|     0.94606|
|XGBoost |`v2`   |`params_v1`|   0.941179|  0.003553|0.941119|     0.94212|
|XGBoost |`v2`   |`params_v2`|   0.945226|  0.003553|0.945170|     0.94603|
|XGBoost |`v2`   |`params_v3`|   0.943904|  0.003468|0.943849|     0.94438|
|XGBoost |`v2`   |`params_v4`|   0.945626|  0.003571|0.945576|     0.94637|

Điểm `params_v1` lấy từ [báo cáo tuần 3](week3_ml_reports.md). Điểm `params_v2` lấy từ các lượt nộp Kaggle tuần 4. Điểm public Kaggle của CatBoost `params_v3` và `params_v4`, cùng điểm của LightGBM `params_v4`, đều từ lượt nộp feature `v1`. XGBoost có điểm cho feature `v2` với `params_v3` và cho cả hai bộ feature với `params_v4`. Dấu — biểu thị cấu hình chưa có điểm Kaggle trong báo cáo.

### Nhận xét trên Kaggle

- **XGBoost** hưởng lợi rõ nhất khi dùng `params_v2`. Điểm tăng từ **0.94082 lên 0.94528** trên feature `v1` (+0.00446) và từ **0.94212 lên 0.94603** trên feature `v2` (+0.00391). Trên feature `v2`, giảm `max_depth` từ 4 xuống 3 với `params_v4` nâng điểm từ **0.94603** lên **0.94637** (+0.00034). Trên feature `v1`, cùng thay đổi này nâng điểm từ **0.94528** lên **0.94606** (+0.00078). Trên feature `v2`, `params_v3` với `max_depth=5` đạt **0.94438**, thấp hơn `params_v2` **0.00165**.
- **CatBoost** giảm điểm trên cả hai bộ feature khi tăng `depth`. Điểm giảm **0.00128** trên `v1` và **0.00063** trên `v2`. Trên feature `v1`, giảm `depth` từ 6 xuống 5 rồi 4 nâng điểm Kaggle từ **0.94577** lên **0.94608** rồi **0.94624**.
- **LightGBM** cũng giảm điểm khi tăng `num_leaves`, giảm **0.00203** trên `v1` và **0.00192** trên `v2`. Trên feature `v1`, `params_v4` đạt **0.94617**, tăng **0.00153** so với `params_v1` và là điểm Kaggle cao nhất đã ghi nhận của LightGBM.
- **LR** giữ nguyên điểm ở độ chính xác công bố khi giảm `C`, đạt **0.94294** trên `v1` và **0.94302** trên `v2`.

Với CatBoost, đổi từ `params_v1` sang `params_v2` làm giảm điểm Kaggle trên cả feature `v1` (0.94577 xuống 0.94449) và feature `v2` (0.94561 xuống 0.94498). Khi giữ cố định `params_v2` và chỉ đổi feature từ `v1` sang `v2`, điểm CatBoost tăng từ 0.94449 lên 0.94498.

XGBoost `feature v2 + params_v4` đạt điểm public Kaggle cao nhất trong các mô hình đơn dùng `params_v1` đến `params_v4` (**0.94637**), còn LightGBM với feature `v1` và `params_v4` đạt OOF AUC cao nhất trong bảng (**0.945781**).

Độ lệch chuẩn trong bảng là độ lệch chuẩn mẫu của AUC trên 5 fold. OOF AUC được tính trên toàn bộ dự đoán ngoài fold.

### Tác động của `params_v2`

Chênh lệch OOF AUC được tính bằng điểm `params_v2` trừ điểm `params_v1` trước khi làm tròn.

| Mô hình | Δ OOF trên feature `v1` | Fold cải thiện | Δ OOF trên feature `v2` | Fold cải thiện |
|---|---:|---:|---:|---:|
| LR | +0.000002 | 4/5 | +0.000002 | 3/5 |
| CatBoost | -0.000744 | 0/5 | -0.001073 | 0/5 |
| LightGBM | -0.002889 | 0/5 | -0.003267 | 0/5 |
| XGBoost | +0.004251 | 5/5 | +0.004051 | 5/5 |

- **XGBoost** cải thiện rõ nhất ở cả hai bộ feature. Cấu hình `feature v1 + params_v2` đạt OOF AUC **0.945414**, cao nhất trong các cấu hình dùng `params_v1` hoặc `params_v2`. CatBoost `feature v1 + params_v1` đạt **0.945195**.
- **CatBoost và LightGBM** đều giảm OOF AUC khi chuyển sang `params_v2` trên cả hai bộ feature. Xét theo OOF, cấu hình tốt nhất của mỗi mô hình vẫn là `feature v1 + params_v1`.
- **Logistic Regression** thay đổi khoảng 0.000002 OOF AUC trên mỗi bộ feature khi giảm `C`.

### Trả lời bốn câu hỏi thử nghiệm

1. **CatBoost — Tăng `depth` từ 6 lên 7 có học thêm tương tác hữu ích không?** Cây sâu hơn có thể biểu diễn thêm tương tác, nhưng kết quả lần này chưa cho thấy lợi ích. AUC giảm ở cả 5 fold trên mỗi bộ feature và điểm Kaggle giảm trên cả `v1` lẫn `v2`.
2. **LightGBM — Tăng `num_leaves` từ 31 lên 63 có cải thiện AUC không?** Số lá tối đa lớn hơn cho phép cây chia dữ liệu chi tiết hơn. Trong lần chạy này, AUC giảm ở cả 5 fold trên mỗi bộ feature và điểm Kaggle cũng giảm.
3. **XGBoost — Giảm `max_depth` từ 6 xuống 4 có giúp tổng quát tốt hơn không?** Kết quả ủng hộ mức 4 trong cấu hình đã thử. AUC tăng ở cả 5 fold trên mỗi bộ feature, OOF AUC tăng lần lượt **0.004251** và **0.004051**, còn điểm Kaggle tăng trên cả hai bộ feature.
4. **LR — Tăng mức phạt L2 bằng cách giảm `C` từ 1.0 xuống 0.1 có cải thiện AUC không?** OOF AUC chỉ tăng khoảng **0.000002** trên mỗi bộ feature và điểm Kaggle giữ nguyên ở số chữ số hiển thị. Mức phạt mạnh hơn khuyến khích hệ số nhỏ hơn. Báo cáo chưa đối chiếu hệ số đã fit để đo mức thay đổi thực tế.

### Tác động của `params_v3`

So sánh với bộ tham số có OOF AUC cao nhất trong hai lần chạy trước của từng mô hình trên cùng bộ feature. Chênh lệch được tính trước khi làm tròn. Cột fold đếm số fold có AUC tăng.

| Mô hình | Bộ tham số đối chiếu | Δ OOF trên feature `v1` | Fold cải thiện | Δ OOF trên feature `v2` | Fold cải thiện |
|---|---|---:|---:|---:|---:|
| LR | `params_v2` | -0.000002 | 1/5 | -0.000002 | 2/5 |
| CatBoost | `params_v1` | +0.000333 | 4/5 | +0.000359 | 5/5 |
| LightGBM | `params_v1` | +0.001712 | 5/5 | +0.001576 | 5/5 |
| XGBoost | `params_v2` | -0.001426 | 0/5 | -0.001321 | 0/5 |

- **CatBoost** với `depth=5` cải thiện OOF trên cả hai bộ feature. Cấu hình `feature v1 + params_v3` dẫn đầu các mô hình đơn tính đến `params_v3` với OOF AUC **0.945528**.
- **LightGBM** với `num_leaves=15` có mức tăng OOF lớn nhất so với cấu hình tốt nhất trước đó của chính mô hình và cải thiện ở cả 5 fold trên mỗi bộ feature.
- **XGBoost** với `max_depth=5` giảm AUC ở cả 5 fold trên mỗi bộ feature so với `max_depth=4`. **LR** với `C=2.0` có mức giảm OOF khoảng 0.000002 trên mỗi bộ feature.

### Tác động của `params_v4`

So từng mô hình trên cùng bộ feature và cùng 5 fold. Chênh lệch OOF AUC được tính trước khi làm tròn.

| Mô hình | Bộ tham số đối chiếu | Δ OOF feature `v1` | Fold cải thiện | Δ OOF feature `v2` | Fold cải thiện |
|---|---|---:|---:|---:|---:|
| LR | `params_v1` | 0.000000 | 0/5 | 0.000000 | 0/5 |
| CatBoost | `params_v3` | +0.000089 | 3/5 | +0.000119 | 3/5 |
| LightGBM | `params_v3` | +0.000488 | 5/5 | +0.000283 | 4/5 |
| XGBoost | `params_v2` | +0.000289 | 5/5 | +0.000406 | 5/5 |

Giảm tiếp tham số của cả ba mô hình cây vẫn làm OOF AUC tăng trên hai bộ feature. LightGBM tăng nhiều nhất trong lần chạy này. Logistic Regression giữ nguyên `C=1.0` và cho OOF AUC trùng với `params_v1`.

## 3. Logistic Regression với spline

Thí nghiệm riêng dùng `run_lr_oof.py` trên 5 fold chung, với `C=1.0`, `solver="liblinear"` và `class_weight="balanced"`. Bản `v3_linear` áp dụng spline cho `customer_age`, `merchant_risk_score`, `velocity_score`, `txn_count_last_24h` và `hours_since_last_txn`. Bộ tiền xử lý spline được fit trên phần train của từng fold.

| Cấu hình | Mean CV ROC AUC | OOF ROC AUC |
|---|---:|---:|
| `v1` | 0.941944 | 0.941900 |
| `v3_linear` | 0.944782 | 0.944745 |

Spline cải thiện AUC ở **5/5 fold**. Mean CV ROC AUC tăng **0.002838** và OOF ROC AUC tăng **0.002845**.

## 4. Kết quả dùng để thử blend

Các ứng viên theo OOF gồm XGBoost `feature v1 + params_v2`, CatBoost `feature v1 + params_v1` và LR `v3_linear`. Dùng các file OOF để so tỷ lệ blend trên cùng tập ID, sau đó áp dụng tỷ lệ đã chọn cho cặp dự đoán test tương ứng.

- XGBoost và CatBoost có kết quả trong `predictions/oof/ml_feature_param/<run>/` và `predictions/test/ml_feature_param/<run>/`, với `<run>` lần lượt là `ml_feature_v1_params_v2` và `ml_feature_v1_params_v1`.
- LR có file `lr_v3_linear.csv` trong `predictions/oof/` và `predictions/test/`.

Sau lần chạy `params_v4`, hai cấu hình đơn có OOF AUC cao nhất đều dùng feature `v1` và `params_v4`. LightGBM đạt **0.945781**, tiếp theo là XGBoost đạt **0.945703**.

### Kết quả blend 50/50

Lấy trung bình dự đoán của **XGBoost `feature v2 + params_v2`** và **CatBoost `feature v1 + params_v1`** theo từng `id`.

| Cấu hình | OOF AUC | Kaggle Score |
|---|---:|---:|
| XGBoost `feature v2 + params_v2` | 0.945170 | 0.94603 |
| CatBoost `feature v1 + params_v1` | 0.945195 | 0.94577 |
| **Blend 50/50** | **0.945752** | **0.94629** |

Blend đạt điểm public Kaggle **0.94629**, thấp hơn **0.00008** so với XGBoost `feature v2 + params_v4` (**0.94637**). OOF AUC tăng **0.000557** so với mô hình đơn có OOF AUC cao hơn trong cặp blend.

### Blend 50/50 với `params_v4`

Blend XGBoost feature `v2` và CatBoost feature `v1`, cả hai dùng `params_v4`, đạt **OOF AUC 0.945979** và **điểm public Kaggle 0.94659**. Blend này hơn blend cũ **0.00030** và hơn mô hình đơn dẫn đầu **0.00022**. [Chi tiết blend v4](pr_for_4_old_model/param_report_v4.md#31-blend-5050-với-params_v4)

## 5. Quyết định cuối

Giữ `params_v4` cho cả bốn mô hình với các bộ feature đã chốt.

| Mô hình | Feature | Tham số giữ lại |
|---|---|---|
| Logistic Regression | `v2` | `C=1.0` |
| CatBoost | `v1` | `depth=4` |
| LightGBM | `v1` | `num_leaves=7` |
| XGBoost | `v2` | `max_depth=3` |

Cả ba mô hình cây đạt OOF AUC cao hơn với `params_v4` so với `params_v5` trên cùng 5 fold. Logistic Regression giữ `C=1.0` vì OOF AUC gần như không đổi ở các mức đã thử. [Đối chiếu chi tiết](pr_for_4_old_model/param_report_v5.md)

## 6. Kết quả EBM

Hai cấu hình EBM dùng feature `v1` và cùng 5 fold trong `validation/folds.csv`.

| Cấu hình EBM | Mean CV AUC | Std CV AUC | OOF AUC | Kaggle Public |
|---|---:|---:|---:|---:|
| Chỉ học hiệu ứng riêng | 0.947797 | 0.003293 | 0.947770 | — |
| 5 tương tác cặp | 0.948228 | 0.003291 | **0.948197** | **0.94850** |

EBM với 5 tương tác cặp dẫn đầu theo cả OOF AUC và Kaggle Public trong các kết quả đã ghi nhận. Điểm Kaggle tăng **0.00177** so với blend XGBoost + CatBoost v7 (**0.94673**). [Kết quả blend v7](pr_for_4_old_model/param_report_v7.md) · [Trang submission Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11/submissions#)
