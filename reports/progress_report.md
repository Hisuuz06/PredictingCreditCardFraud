# Báo cáo Tiến độ Dự án — Kaggle Playground Series S6E11 (Predicting Credit Card Fraud)

**Ngày cập nhật:** 08/12/2026  
**Kế hoạch đối chiếu:** [Ke_hoach_du_an_Kaggle_4_tuan.md](../Ke_hoach_du_an_Kaggle_4_tuan.md)  
**Trạng thái tổng thể:** **Hoàn thành 100% pipeline huấn luyện, ensemble và file nộp cuối cùng (`submissions/submission_final.csv`)**

---

## 1. Tóm tắt tiến độ theo lộ trình 4 tuần

| Tuần | Mục tiêu theo kế hoạch | Trạng thái | Kết quả / Đầu ra đạt được |
| :--- | :--- | :---: | :--- |
| **Tuần 1** | Data Understanding, Schema, Feature `v1`, Stratified 5-Fold & Baseline | **Hoàn thành** | EDA trên toàn bộ `699,960` dòng train / `299,984` dòng test (`56` kiểm tra chất lượng, `0` lỗi); [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb), [data_dictionary.md](data_dictionary.md), [eda_report.md](eda_report.md), [validation/folds.csv](../validation/folds.csv), baseline ML/DL (`0.9412 – 0.9452` CV). |
| **Tuần 2** | Feature Engineering & Phát triển / Tuning mô hình ML & DL | **Hoàn thành** | Phát triển `v2`, `v3_linear` (`SplineTransformer`), chuỗi tuning ML (`params_v1` – `params_v9`), thử nghiệm `RealMLP`; đạt `0.947735` CV ở XGBoost cây nông (`params_v9`). |
| **Tuần 3** | Sinh OOF nhất quán, nâng cấp Feature `Digit-TE` & Ensemble | **Hoàn thành** | Xây dựng [features/digit_te.py](../features/digit_te.py) (`Digit-TE v2`, `216` đặc trưng chống leakage bằng Inner 5-Fold OOF); huấn luyện 5-fold `Logistic GLM`, `LightGBM`, `XGBoost`, `CatBoost`, `WideDeepPeriodicTabResNet`. |
| **Tuần 4** | Đóng băng pipeline, tối ưu Ensemble cuối, kiểm tra Submission & Báo cáo | **Hoàn thành** | Tối ưu `weighted_probit_avg` trên **6 mô hình** ([ensemble/ensemble.py](../ensemble/ensemble.py)) đạt Mean CV **`0.950413 ± 0.003537`**, OOF **`0.950382`**, Kaggle Public **`0.94988`**; xuất `submissions/submission_final.csv` và hoàn thiện tài liệu. |

---

## 2. Tiến độ chi tiết theo từng thành viên

### Người 1 (TV1) — Data, EDA & Feature Engineering nền tảng
- **Đã hoàn thành:**
  - Kiểm tra dữ liệu đầu vào (`check_data.py`), xác nhận `0` missing values ở cả train/test, `0` unseen categories ở test, độ lệch phân phối train–test cực nhỏ (KS $D \le 0.003825$, TVD $\le 0.002310$).
  - Hoàn thiện [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb) với 7 biểu đồ trong `reports/figures/`, [reports/data_dictionary.md](data_dictionary.md) và [reports/eda_report.md](eda_report.md).
  - Xây dựng [features/feature_config.py](../features/feature_config.py), [features/feature_pipeline.py](../features/feature_pipeline.py) (`v1`, `v2`), [features/linear_preprocessor.py](../features/linear_preprocessor.py) (`v3_linear`), và Logistic Regression `lr_v3_linear` đạt `0.944828` CV / `0.94525` Public Score.
  - Hoàn thành báo cáo tuần 3 ([weekly_reports/bao_cao_tv1_tuan3.md](weekly_reports/bao_cao_tv1_tuan3.md)).

### Người 2 (TV2) — Validation & Hệ thống ML truyền thống
- **Đã hoàn thành:**
  - Thiết lập Stratified 5-Fold cố định dùng chung toàn nhóm ([validation/make_folds.py](../validation/make_folds.py) → [validation/folds.csv](../validation/folds.csv)).
  - Xây dựng hệ thống `ml/estimators/`, `ml/trainers/`, `ml/scripts/` cho Logistic Regression, CatBoost, LightGBM, XGBoost và chuỗi cấu hình `params_v1` – `params_v8`, `params_final`.
  - Hoàn thiện tài liệu chạy [ml/RUNBOOK.md](../ml/RUNBOOK.md) và báo cáo tuần 3, tuần 4 ([weekly_reports/week3_ml_reports.md](weekly_reports/week3_ml_reports.md), [weekly_reports/week4_ml_report.md](weekly_reports/week4_ml_report.md)).

### Người 3 (TV3) — Deep Learning, `Digit-TE`, Ensemble & Tích hợp cuối
- **Đã hoàn thành:**
  - Triển khai [features/digit_te.py](../features/digit_te.py) (`Digit-TE v2`: phân rã chữ số + `bool_6_combo` + `cvv__auth__ip` + 15 cặp tương tác + `q64/q128` + tần suất & Inner 5-Fold Log-Odds TE).
  - Triển khai và huấn luyện 5-fold các mô hình cuối:
    - `glm_digit_te` ([ml/scripts/train_glm_digit_te.py](../ml/scripts/train_glm_digit_te.py)): **0.949918** Mean CV.
    - `lightgbm_digit_te`, `xgboost_digit_te`, `catboost_digit_te` ([ml/scripts/train_digit_te_models.py](../ml/scripts/train_digit_te_models.py)): **0.949609 / 0.949587 / 0.949088** Mean CV.
    - `xgboost_v1_p9` ([ml/model_configs/params_v9.py](../ml/model_configs/params_v9.py)): **0.947735** Mean CV.
    - `tabresnet_digit_te` ([dl/scripts/train_tabresnet_digit_te.py](../dl/scripts/train_tabresnet_digit_te.py)): **0.947702** Mean CV.
  - Xây dựng [ensemble/ensemble.py](../ensemble/ensemble.py) đối chiếu 7 phương pháp blend, chọn `weighted_probit_avg` và xuất `submissions/submission_final.csv`.
  - Cập nhật nhật ký thí nghiệm ([evaluation/experiment_log.csv](../evaluation/experiment_log.csv)), [README.md](../README.md) và tài liệu trình bày chi tiết ([reports/project_overview.md](project_overview.md)).

---

## 3. Kết quả định lượng đạt được đến thời điểm hiện tại

### So sánh 6 mô hình thành phần & Ensemble cuối ([evaluation/ensemble_results.json](../evaluation/ensemble_results.json))

| Thành phần | Mean 5-Fold CV ± Std | OOF AUC | Trọng số trong Probit Blend |
| :--- | :---: | :---: | :---: |
| `glm_digit_te` | 0.949918 ± 0.003652 | 0.949885 | 41.55% |
| `lightgbm_digit_te` | 0.949609 ± 0.003542 | 0.949569 | 7.38% |
| `xgboost_digit_te` | 0.949587 ± 0.003585 | 0.949552 | 18.27% |
| `catboost_digit_te` | 0.949088 ± 0.003762 | 0.949033 | 14.21% |
| `xgboost_v1_p9` | 0.947735 ± 0.003354 | 0.947703 | 11.32% |
| `tabresnet_digit_te` | 0.947702 ± 0.003701 | 0.947664 | 7.27% |
| **Ensemble (`weighted_probit_avg`)** | **0.950413 ± 0.003537** | **0.950382** | **Kaggle Public: 0.94988** |

### Mốc tăng trưởng điểm số
- Baseline ML/DL tuần 1: `0.941230 – 0.945244` CV (Public `0.94082 – 0.94577`).
- Tuning cây nông + Spline tuần 2: `0.944828 – 0.947780` CV (Public `0.94525 – 0.94820`).
- `Digit-TE v1` + Probit Blend (4 mô hình): `0.949891` CV (Public `0.94969`).
- **`Digit-TE v2` + `xgboost_v1_p9` + Probit Blend (6 mô hình cuối): `0.950413` CV (Public `0.94988`).**

---

## 4. Trạng thái rà soát & dọn dẹp codebase gần nhất

- Đã gỡ bỏ hoàn toàn mã nguồn, cấu hình, thư viện (`interpret-core==0.7.8`) và các file artifact/báo cáo riêng của nhánh `EBM` (do không nằm trong 6 mô hình cuối).
- Đã dọn thư mục tạm `tmp/` và file submission lẻ `submission_lr_v3_linear.csv` ở thư mục gốc.
- Đã kiểm tra lại CLI (`train_ml_feature_versions.py`, `predict_ml_feature_versions.py`), `ml.model_configs`, và `ensemble.ensemble_config` đều hoạt động sạch sẽ.

---

## 5. Việc cần làm tiếp (Hoàn thiện bàn giao)
1. **Commit & push** các thay đổi dọn dẹp EBM/tài liệu hiện có ở local lên nhánh GitHub (`Hung` / `main`).
2. **Rà soát slide / báo cáo nộp cuối** dựa trên [reports/project_overview.md](project_overview.md) và [output/pdf/bao_cao_kaggle_playground_s6e11.pdf](../output/pdf/bao_cao_kaggle_playground_s6e11.pdf) để chuẩn bị bảo vệ đồ án.
