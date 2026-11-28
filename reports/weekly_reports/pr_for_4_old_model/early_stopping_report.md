# Báo cáo early stopping với params_v7

So sánh 750 vòng cố định với early stopping 50 trên cùng 5 fold hiện có. CatBoost và LightGBM dùng feature `v1`, XGBoost dùng `v2`. Mỗi fold theo dõi ROC-AUC validation, lưu model ở vòng tốt nhất và chạy tối đa 750 vòng. Đã đối chiếu 699.960 dòng OOF theo ID, nhãn và fold cho mỗi model. Ba submission đều có 299.984 dòng đúng thứ tự ID; điểm Kaggle Public của blend ES50 được ghi ở phần cuối.

| Mô hình | Feature | Mean CV cố định | Mean CV ES50 | OOF cố định | OOF ES50 | Δ OOF | Fold tăng | Vòng tốt nhất TB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | `v1` | 0.946053 | 0.946054 | 0.946003 | 0.945945 | -0.000059 | 4/5 | 641.8 |
| CatBoost | `v1` | 0.945877 | 0.945924 | 0.945828 | 0.945864 | +0.000036 | 5/5 | 616.2 |
| XGBoost | `v2` | 0.945763 | 0.945909 | 0.945717 | 0.945849 | +0.000131 | 3/5 | 611.2 |

Δ OOF tính bằng ES50 trừ mốc 750 vòng, trước khi làm tròn.

## CatBoost và XGBoost

### CatBoost `v1`

| Fold | AUC 750 vòng | AUC ES50 | Chênh lệch | Vòng tốt nhất |
|---:|---:|---:|---:|---:|
| 0 | 0.943714 | 0.943811 | +0.000096 | 705 |
| 1 | 0.947833 | 0.947848 | +0.000015 | 682 |
| 2 | 0.950868 | 0.950873 | +0.000006 | 627 |
| 3 | 0.945829 | 0.945834 | +0.000005 | 437 |
| 4 | 0.941141 | 0.941252 | +0.000111 | 630 |

Số vòng trong model đã lưu giảm trung bình 17.8%.

[CV cố định](../../../evaluation/ml_feature_param/ml_feature_v1_params_v7/catboost_cv_results.csv) · [CV ES50](../../../evaluation/ml_feature_param/ml_feature_v1_params_v7_es50/catboost_cv_results.csv) · [Submission](../../../submissions/ml_feature_param/ml_feature_v1_params_v7_es50/submission_catboost.csv)

### XGBoost `v2`

| Fold | AUC 750 vòng | AUC ES50 | Chênh lệch | Vòng tốt nhất |
|---:|---:|---:|---:|---:|
| 0 | 0.943810 | 0.944443 | +0.000633 | 606 |
| 1 | 0.947854 | 0.948026 | +0.000172 | 644 |
| 2 | 0.949803 | 0.950179 | +0.000376 | 581 |
| 3 | 0.946277 | 0.946269 | -0.000009 | 566 |
| 4 | 0.941069 | 0.940628 | -0.000441 | 659 |

Số vòng trong model đã lưu giảm trung bình 18.5%.

[CV cố định](../../../evaluation/ml_feature_param/ml_feature_v2_params_v7/xgboost_cv_results.csv) · [CV ES50](../../../evaluation/ml_feature_param/ml_feature_v2_params_v7_es50/xgboost_cv_results.csv) · [Submission](../../../submissions/ml_feature_param/ml_feature_v2_params_v7_es50/submission_xgboost.csv)

## LightGBM

### Thiết lập

So sánh LightGBM feature `v1` dùng `params_v7` theo hai cách. Bản đối chứng dùng cố định 750 vòng. Bản `_es50` theo dõi ROC-AUC trên tập validation của từng fold, dừng sau 50 vòng liên tiếp không cải thiện hoặc khi chạm giới hạn 750 vòng, và lưu model ở vòng có AUC tốt nhất. Hai lần chạy dùng chung 5 fold, `num_leaves=7`, `learning_rate=0.05`, `class_weight=balanced` và seed 42. Đã đối chiếu ID, nhãn và fold trên 699.960 dòng OOF.

### Kết quả

| Chỉ số | Cố định 750 vòng | Early stopping 50 | Chênh lệch |
|---|---:|---:|---:|
| Mean CV AUC | 0,946053039 | 0,946053728 | +0,000000689 |
| Độ lệch chuẩn AUC giữa các fold | 0,003783045 | 0,003748561 | −0,000034484 |
| OOF AUC | **0,946003314** | 0,945944775 | **−0,000058539** |

| Fold | AUC 750 vòng | AUC early stopping | Chênh lệch | Vòng tốt nhất |
|---:|---:|---:|---:|---:|
| 0 | 0,944044 | 0,944049 | +0,000004 | 749 |
| 1 | 0,947897 | 0,947914 | +0,000016 | 746 |
| 2 | 0,950764 | 0,950649 | −0,000116 | 499 |
| 3 | 0,946718 | 0,946804 | +0,000086 | 479 |
| 4 | 0,940841 | 0,940853 | +0,000012 | 736 |

Chênh lệch được tính trước khi làm tròn. AUC tăng ở 4/5 fold, nhưng mức tăng và giảm gần như triệt tiêu nhau khi lấy trung bình. OOF AUC tính trên toàn bộ dự đoán gộp từ 5 fold, nên có thể cho thứ hạng khác Mean CV AUC.

### Kết luận

**Early stopping 50 chưa cho thấy cải thiện AUC đáng kể.** Mean CV AUC gần như ngang nhau, còn OOF AUC giảm khoảng 0,000059. Nếu chọn theo OOF AUC, giữ LightGBM `v1 + params_v7` cố định 750 vòng làm mốc.

Model lưu lại có trung bình **641,8 vòng mỗi fold**, ít hơn khoảng **14,4%** so với bản cố định. Hai fold chọn vòng 499 và 479, còn ba fold chọn vòng 736 trở lên. Đây là số vòng trong model đã lưu. Thời gian train và dự đoán chưa được đo.

Submission early stopping có 299.984 dòng theo đúng thứ tự ID của mẫu Kaggle. Chưa có điểm Kaggle Public được ghi nhận cho hai cấu hình LightGBM đơn trong phép so sánh này.

- [Kết quả cố định 750 vòng](../../../evaluation/ml_feature_param/ml_feature_v1_params_v7/lightgbm_meta.json)
- [Kết quả early stopping 50](../../../evaluation/ml_feature_param/ml_feature_v1_params_v7_es50/lightgbm_meta.json)
- [AUC theo fold](../../../evaluation/ml_feature_param/ml_feature_v1_params_v7_es50/lightgbm_cv_results.csv)
- [Submission early stopping 50](../../../submissions/ml_feature_param/ml_feature_v1_params_v7_es50/submission_lightgbm.csv)

## Blend CatBoost + XGBoost

Blend lấy trung bình 50/50 điểm dự đoán của CatBoost `v1` và XGBoost `v2`, cùng dùng `params_v7`.

| Cấu hình | OOF AUC | Kaggle Public |
|---|---:|---:|
| 750 vòng cố định | 0,946217 | **0,94673** |
| Early stopping 50 | **0,946271** | 0,94669 |
| Chênh lệch ES50 so với 750 vòng | +0,000054 | −0,00004 |

Early stopping tăng nhẹ OOF AUC, còn bản cố định nhỉnh hơn nhẹ trên Kaggle Public. Điểm Public của bản ES50 do người nộp cung cấp. [Trang submission Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11/submissions#)

[File blend ES50](../../../submissions/blend/submission_blend_xgboost_v2_params_v7_es50_catboost_v1_params_v7_es50.csv) · [Báo cáo blend cố định](param_report_v7.md)
