# Tổng quan & Trình bày Chi tiết Dự án: Predicting Credit Card Fraud (Kaggle S6E11)

Tài liệu này tổng hợp đầy đủ bài toán, dữ liệu, kiến trúc pipeline, kỹ thuật tạo đặc trưng (`Digit-TE`), các mô hình Machine Learning & Deep Learning, phương pháp kết hợp (`Probit Ensemble`), tiến trình cải thiện điểm số và hướng dẫn tái lập toàn bộ kết quả cuối cùng của dự án.

---

## 1. Tổng quan bài toán & Dữ liệu

- **Bài toán:** Phân loại nhị phân (*Binary Classification*) dự đoán xác suất giao dịch thẻ tín dụng gian lận (`is_fraud` $\in [0, 1]$) từ cuộc thi **Kaggle Playground Series S6E11 – Predicting Credit Card Fraud**.
- **Chỉ số đánh giá chính:** **ROC AUC** (xếp hạng xác suất dự đoán trên toàn tập dữ liệu).
- **Quy mô dữ liệu ([reports/eda_report.md](eda_report.md)):**
  - Tập huấn luyện (`data/raw/train.csv`): **699,960 dòng × 26 cột** (`id`, nhãn `is_fraud`, và **24 đặc trưng gốc**).
  - Tập kiểm tra (`data/raw/test.csv`): **299,984 dòng × 25 cột** (`id` và 24 đặc trưng gốc).
- **Phân loại 24 đặc trưng gốc ([features/feature_config.py](../features/feature_config.py)):**
  - **13 biến số (`NUM_COLS`):** `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes`.
  - **5 biến danh mục (`CAT_COLS`):** `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`.
  - **6 biến boolean (`BOOL_COLS`):** `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`.
- **Mất cân bằng lớp & chất lượng dữ liệu:**
  - Tỷ lệ gian lận trong `train.csv`: **11,689 / 699,960 = 1.6700%** (98.3300% giao dịch hợp lệ). Do mất cân bằng mạnh, Accuracy không phản ánh được năng lực mô hình, nên toàn dự án tối ưu và đánh giá theo **ROC AUC**.
  - **56 kiểm tra chất lượng** trong [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb) đều đạt: `0` giá trị thiếu (missing) ở cả train/test, `0` mức danh mục chưa gặp ở test, sai lệch phân phối train–test rất nhỏ (KS $D$ lớn nhất `0.003825`, TVD lớn nhất `0.002310`).
- **Phân tích tín hiệu rủi ro nổi bật từ EDA:**
  - Các biến đơn lẻ có $|$Spearman$|$ cao nhất với nhãn: `cvv_retry_count` (`0.1936`), `ip_country_mismatch` (`0.1483`), `is_foreign_transaction` (`0.1128`), `merchant_risk_score` (`0.1105`), `is_new_merchant` (`0.1014`), `billing_shipping_mismatch` (`0.1011`).
  - Các nhóm có tỷ lệ gian lận quan sát cao nhất: `ip_country_mismatch=True` (`16.50%`), `is_ai_generated_scam_attempt=True` (`15.22%`), `billing_shipping_mismatch=True` (`12.99%`), `is_foreign_transaction=True` (`12.57%`), `merchant_category="Gift Cards"` (`7.30%`), `auth_method="No Authentication"` (`6.44%`).

---

## 2. Chiến lược Validation & Quy tắc Chống Data Leakage

Mọi mô hình ML, DL và Ensemble trong dự án đều dùng chung một tệp chia fold cố định tại [validation/folds.csv](../validation/folds.csv) do [validation/make_folds.py](../validation/make_folds.py) sinh ra:

- **Phương pháp:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Phân bố từng fold:** mỗi fold gồm đúng **139,992 dòng**, trong đó có **2,337 – 2,338 ca gian lận** (tỷ lệ ổn định `1.6694% – 1.6701%`).
- **Nguyên tắc chống rò rỉ dữ liệu (*Leakage-free*):**
  1. Mọi bước biến đổi có học tham số (`QuantileTransformer`, `SplineTransformer`, `StandardScaler`, `OneHotEncoder`, `DigitTEEncoder`) đều chỉ `fit` trên phần `fold != k` (*train fold*) và `transform` trên `fold == k` (*validation fold*) cùng `test`.
  2. Riêng với Target Encoding trong `DigitTEEncoder`, dữ liệu train của mỗi outer fold tiếp tục được chia **Inner 5-Fold Stratified OOF** để sinh `te_logit_*` cho chính tập train, tránh hiện tượng mô hình tự ghi nhớ nhãn khi train.
  3. Toàn bộ 6 mô hình trong ensemble cuối cùng căn chỉnh chung `id`, `fold`, và `y_true` từ `validation/folds.csv` trước khi tối ưu trọng số blend.

> **Lưu ý về loại mô hình:** Dự án chỉ sử dụng các mô hình Machine Learning và Deep Learning cho dữ liệu bảng (Logistic GLM, LightGBM, XGBoost, CatBoost, Wide&Deep TabResNet); **không sử dụng bất kỳ Large Language Model (LLM) nào**.

---

## 3. Kiến trúc thư mục của dự án

```text
machine-learning/
├── check_data.py                  # Kiểm tra schema, missing, ID và phân bố train/test
├── requirements.txt               # Danh sách thư viện (.venv)
├── README.md                      # Tài liệu tổng quan & lệnh tái lập pipeline cuối
├── data/raw/                      # Dữ liệu gốc Kaggle (train.csv, test.csv, sample_submission.csv)
├── validation/
│   ├── make_folds.py              # Tạo Stratified 5-Fold cố định (seed=42)
│   └── folds.csv                  # Bảng gán fold dùng chung cho mọi mô hình
├── features/
│   ├── feature_config.py          # Định nghĩa schema cột, RISK_FLAGS, SPLINE_COLS, changelog v1/v2/v3_linear
│   ├── feature_pipeline.py        # Pipeline feature v1 và v2 (row-wise)
│   ├── linear_preprocessor.py     # Tiền xử lý spline + scaler cho mô hình tuyến tính/MLP cũ
│   └── digit_te.py                # Bộ tạo đặc trưng Digit-TE v2 (Digit decomposition + Freq + Inner-OOF TE)
├── ml/
│   ├── model_configs/             # Các phiên bản bộ siêu tham số (params_v1..params_v9, params_final)
│   ├── estimators/ & trainers/    # Wrapper và vòng train CV cho pipeline ML truyền thống
│   └── scripts/
│       ├── train_glm_digit_te.py  # Train 5-fold Logistic GLM trên Digit-TE
│       ├── train_digit_te_models.py # Train 5-fold LightGBM, XGBoost, CatBoost trên Digit-TE
│       ├── train_ml_feature_versions.py / predict_ml_feature_versions.py # Chạy v1/v2 theo params_v*
│       └── train_ml_baselines.py / predict_ml_baselines.py               # Baseline trên cột gốc
├── dl/
│   ├── models/mlp_model.py        # Định nghĩa SmoothClipper, PeriodicEmbedding, MLP / RealMLP
│   ├── trainers/                  # Trainer CV cho các thử nghiệm MLP trước đó
│   └── scripts/
│       ├── train_tabresnet_digit_te.py # Train 5-fold Wide&Deep Periodic TabResNet trên Digit-TE
│       └── train_mlp.py / predict_mlp.py # Script chạy các biến thể MLP cũ
├── ensemble/
│   ├── ensemble_config.py         # Danh sách 6 mô hình thành phần & đường dẫn output cuối
│   └── ensemble.py                # Đánh giá 7 chiến lược blend OOF và xuất submission_final.csv
├── evaluation/                    # Log kết quả CV từng fold, JSON đánh giá & experiment_log.csv
├── predictions/                   # Dự đoán OOF (predictions/oof/) và Test (predictions/test/)
├── submissions/                   # Các file submission thử nghiệm và submission_final.csv
├── notebooks/01_eda.ipynb         # Notebook phân tích dữ liệu và xuất biểu đồ
└── reports/                       # Báo cáo EDA, Data Dictionary, báo cáo tuần và tổng quan dự án
```

---

## 4. Tiến hóa Feature Engineering

Dự án phát triển đặc trưng qua 4 giai đoạn chính:

1. **`v1` ([features/feature_pipeline.py](../features/feature_pipeline.py)):** Giữ nguyên 24 cột gốc; chuyển `BOOL_COLS` sang `int` và `CAT_COLS` sang `pd.Categorical` cố định theo tập train.
2. **`v2` ([features/feature_pipeline.py](../features/feature_pipeline.py)):** Thêm các biến tính theo từng dòng (*row-wise*): `log_amount`, `amount_to_balance`, `txn_per_hour`, `risk_flag_count`, `no_auth`, `is_night`, `velocity_x_merchant_risk`, và `hour_sin`/`hour_cos` (cho DL).
3. **`v3_linear` ([features/linear_preprocessor.py](../features/linear_preprocessor.py)):** Áp dụng cho mô hình tuyến tính và mạng nơ-ron: dùng `SplineTransformer(n_knots=8, degree=3)` trên 5 biến có quan hệ phi tuyến (`customer_age`, `merchant_risk_score`, `velocity_score`, `txn_count_last_24h`, `hours_since_last_txn`).
4. **`Digit-TE v2` ([features/digit_te.py](../features/digit_te.py)) — Đột phá chính của dự án:**
   - **Phân rã chữ số (*Digit Decomposition*):** Trên 6 biến số liên tục (`amount_usd`, `hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd`, `velocity_score`, `merchant_risk_score`), tách phần thập phân (`frac`, `d_m1`, `d_m2`), các chữ số phần nguyên (`d0`, `d1`, `d2`, cặp `d1_d0`, `d0_dm1`), chữ số đầu (`lead`), phần nguyên (`_int`), mức làm tròn (`bin10`, `exact`, `bin100`) và các bin phân vị `q64`, `q128` (fit theo outer-train fold).
   - **Tổ hợp tương tác rủi ro (*Interaction Keys*):**
     - `bool_6_combo`: ghép toàn bộ 6 cờ boolean thành chuỗi tổ hợp rủi ro.
     - `cvv__auth__ip`: bộ ba `cvv_retry_count` + `auth_method` + `ip_country_mismatch`.
     - **15 cặp tương tác 2 chiều (`PAIR_TE_DEFS`)** như `merchant_category__auth_method`, `cvv_retry_count__prior_disputes`, `customer_age__card_age_months`, `time_of_day_hour__day_of_week`, `is_ai_generated_scam_attempt__auth_method`, v.v.
     - **2 cặp chéo chữ số liên tục:** `amt_frac__hrs_frac`, `vel_int__risk_int`.
   - **Mã hóa tần suất & Log-Odds Target Encoding:** Từ **108 khóa rời rạc** (18 cột cơ sở + 2 tổ hợp 3/6 chiều + 15 cặp + 71 khóa phân rã/bin số liên tục + 2 cặp chéo), `DigitTEEncoder` tạo:
     - **108 cột tần suất (`freq_*`):** $\log(1 + 1000 \times \text{freq})$.
     - **108 cột Smoothed Logit TE (`te_logit_*`):**
       $$\text{smoothed} = \frac{\text{sums} + m \cdot \bar{y}}{\text{counts} + m}, \quad \text{te\_logit} = \text{logit}(\text{smoothed}) - \text{logit}(\bar{y})$$
       với `smoothing = 20.0`, tính bằng **Inner 5-Fold OOF** trên tập train của mỗi fold.
   - **Tổng đầu ra:** **216 đặc trưng `Digit-TE`** kết hợp với **24 cột gốc** = **240 đặc trưng**.

---

## 5. Chi tiết 6 mô hình thành phần trong Pipeline cuối

Pipeline cuối cùng ([ensemble/ensemble_config.py](../ensemble/ensemble_config.py)) kết hợp **6 mô hình** thuộc **4 họ kiến trúc khác nhau** trên cùng 5 fold ([evaluation/ensemble_results.json](../evaluation/ensemble_results.json)):

| Mô hình | Họ mô hình | Đặc trưng | Cấu hình / Siêu tham số chính | Mean 5-Fold CV ± Std | OOF AUC | Trọng số Probit Blend | Script |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`glm_digit_te`** | Tuyến tính (Logistic GLM) | `Digit-TE v2` + 24 cột gốc | `LogisticRegression(C=0.2, solver="lbfgs", max_iter=1000)` + `Spline(8 knots, deg=3)` + `QuantileTransformer(1000, normal)` + `OneHotEncoder` + `StandardScaler` | **0.949918 ± 0.003652** | **0.949885** | **41.55%** | [train_glm_digit_te.py](../ml/scripts/train_glm_digit_te.py) |
| **`lightgbm_digit_te`** | GBDT (LightGBM) | `Digit-TE v2` + 24 cột gốc | `n_estimators=4000`, `num_leaves=6`, `lr=0.025`, `colsample=0.3`, `subsample=0.8`, `min_child_samples=150`, `max_bin=512`, `reg_lambda=10.0`, `early_stopping=120` | 0.949609 ± 0.003542 | 0.949569 | 7.38% | [train_digit_te_models.py](../ml/scripts/train_digit_te_models.py) |
| **`xgboost_digit_te`** | GBDT (XGBoost) | `Digit-TE v2` + 24 cột gốc | `n_estimators=4000`, `max_depth=3`, `lr=0.025`, `colsample=0.3`, `subsample=0.8`, `min_child_weight=30`, `max_bin=512`, `reg_lambda=10.0`, `early_stopping=120` | 0.949587 ± 0.003585 | 0.949552 | 18.27% | [train_digit_te_models.py](../ml/scripts/train_digit_te_models.py) |
| **`catboost_digit_te`** | GBDT (CatBoost) | `Digit-TE v2` + 24 cột gốc | `iterations=4000`, `depth=3`, `lr=0.04`, `l2_leaf_reg=8.0`, `early_stopping=120` | 0.949088 ± 0.003762 | 0.949033 | 14.21% | [train_digit_te_models.py](../ml/scripts/train_digit_te_models.py) |
| **`xgboost_v1_p9`** | GBDT (XGBoost) | `v1` (24 cột gốc, **không** TE) | `params_v9`: `n_estimators=4000`, `max_depth=2`, `lr=0.03`, `subsample=0.8`, `colsample=0.8`, `min_child_weight=20`, `max_bin=512`, `reg_lambda=2.0`, `scale_pos_weight=1.0`, `early_stopping=100` | 0.947735 ± 0.003354 | 0.947703 | 11.32% | [params_v9.py](../ml/model_configs/params_v9.py) |
| **`tabresnet_digit_te`** | Deep Learning (PyTorch) | `Digit-TE v2` + 24 cột gốc | `WideDeepPeriodicTabResNet`: Wide skip + `PeriodicEmbedding(n_bins=6)` + `GaussianNoise(0.10)` + 1 `TabResBlock(dim=128, dropout=0.35)` + `SmoothClipper(4.0)` + `AdamW(lr=1.5e-3, wd=2e-3)` + `CosineAnnealingLR`, 6 epochs, `batch_size=2048` | 0.947702 ± 0.003701 | 0.947664 | 7.27% | [train_tabresnet_digit_te.py](../dl/scripts/train_tabresnet_digit_te.py) |

### Lý do thiết kế tổ hợp 6 mô hình
1. **`glm_digit_te` dẫn đầu đơn lẻ (`0.949918` CV):** Vì `Digit-TE` đã quy đổi từng chữ số, bin phân vị và cặp tương tác sang log-odds (`te_logit_*`), mô hình tuyến tính có spline (`QuantileTransformer` + `SplineTransformer`) khai thác trực tiếp tính cộng tính của log-odds một cách mượt mà và ít overfit hơn cây quyết định.
2. **Ba mô hình cây trên `Digit-TE` (`num_leaves=6` / `depth=3`) + regularization cao (`reg_lambda=8–10`, `colsample=0.3`):** Bổ sung khả năng chia ngưỡng phi tuyến bậc 2–3 mà mô hình GLM không nắm bắt được.
3. **Giữ `xgboost_v1_p9` dùng thuần đặc trưng gốc (`v1`, `max_depth=2`):** Dù điểm đơn lẻ thấp hơn nhóm `Digit-TE` (`0.947735`), việc không phụ thuộc vào Target Encoding giúp giảm tương quan lỗi với 5 mô hình còn lại và tăng điểm ensemble rõ rệt.
4. **Wide&Deep Periodic TabResNet (`tabresnet_digit_te`):** Mang lại đa dạng kiến trúc từ Deep Learning (biểu diễn tuần hoàn `sin/cos` trên biến số liên tục + nhánh Wide tuyến tính + khối Residual `BatchNorm–SiLU–Dropout`).

---

## 6. Phương pháp Ensemble & Kết quả cuối cùng

Script [ensemble/ensemble.py](../ensemble/ensemble.py) tự động đối chiếu 7 chiến lược trộn dự đoán trên toàn bộ OOF 5-fold ([evaluation/ensemble_results.json](../evaluation/ensemble_results.json)):

| Phương pháp Ensemble | Mean 5-Fold CV ± Std | OOF AUC | Ghi chú |
| :--- | :---: | :---: | :--- |
| `equal_prob_avg` | 0.950241 ± 0.003511 | 0.950214 | Trung bình cộng xác suất đều nhau |
| `equal_rank_avg` | 0.950326 ± 0.003512 | 0.950298 | Trung bình thứ hạng đều nhau |
| `equal_probit_avg` | 0.950327 ± 0.003508 | 0.950300 | Trung bình trong không gian Probit đều nhau |
| `weighted_prob_avg` | 0.950348 ± 0.003555 | 0.950318 | Trọng số tối ưu trực tiếp trên xác suất |
| `stacking_logit_lr` | 0.950375 ± 0.003527 | 0.950302 | Meta-learner Logistic Regression trên logit (nested OOF) |
| `weighted_rank_avg` | 0.950398 ± 0.003538 | 0.950366 | Trọng số tối ưu trên thứ hạng |
| **`weighted_probit_avg` (Được chọn)** | **0.950413 ± 0.003537** | **0.950382** | **Tối ưu trên không gian Probit ($\Phi^{-1}$), Kaggle Public: `0.94988`** |

### Cách hoạt động của `weighted_probit_avg`
1. Cắt biên xác suất từng mô hình vào `[1e-6, 1 - 1e-6]` và ánh xạ sang phân vị chuẩn hóa bằng hàm nghịch đảo phân phối chuẩn tắc: $z_i = \Phi^{-1}(p_i)$.
2. Tìm bộ trọng số không âm $\sum_i w_i = 1$:
   - Khởi tạo bằng `SLSQP` tối ưu log-loss trên $\Phi(\sum_i w_i z_i)$.
   - Tinh chỉnh tiếp bằng `Nelder-Mead` tối ưu trực tiếp `-roc_auc_score` trên tập con phân tầng `200,000` mẫu (`random_state=42`) rồi kiểm chứng trên toàn tập OOF 699,960 dòng.
3. Chuyển ngược về xác suất dự đoán cuối cùng: $\hat{p}_{\text{final}} = \Phi\left(\sum_i w_i z_i\right)$ và xuất file nộp cuối tại `submissions/submission_final.csv` (`299,984` dòng).

---

## 7. Tiến trình cải thiện qua các giai đoạn ([evaluation/experiment_log.csv](../evaluation/experiment_log.csv))

| Giai đoạn | Mô hình / Thử nghiệm tiêu biểu | Mean CV AUC | OOF AUC | Kaggle Public | Bước cải tiến chính |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Baseline** | XGBoost / LR / MLP / LightGBM / CatBoost (`v1`) | 0.941230 – 0.945244 | 0.941162 – 0.945195 | 0.94082 – 0.94577 | Dùng chung Stratified 5-Fold (`folds.csv`) |
| **2. Spline & Tuning (`v3_linear`, `params_v7`)** | `lr_v3_linear`, `dl_mlp_v3_linear`, `ml_lightgbm_v1_p7` | 0.943925 – 0.946053 | 0.943691 – 0.946003 | 0.94525 – 0.94569 | Thêm `SplineTransformer` cho biến phi tuyến; giảm độ sâu cây (`num_leaves=7`, `depth=4`) |
| **3. Cây cực nông + Không reweight (`params_v9`)** | `ml_xgboost_v1_p9`, `ensemble_weighted_rank_avg_4models` | 0.947735 → 0.947780 | 0.947703 → 0.947738 | 0.94820 | `max_depth=2`, bỏ `class_weight`/`scale_pos_weight`, tăng `max_bin=512` + `early_stopping` |
| **4. `Digit-TE v1` + Probit 4 models** | `glm_digit_te`, GBDT, `tabresnet_digit_te` → Probit Blend | 0.949891 | 0.949858 | 0.94969 | Phân rã chữ số + Inner-OOF Smoothed Logit TE + TabResNet |
| **5. `Digit-TE v2` + Probit 5 models** | Thêm `bool_6_combo`, cặp `cvv/age`, `2-digit pairs`, `q128` | 0.950381 | 0.950351 | 0.94973 | Đột phá vượt mốc `0.950+` CV ở cả 5 fold |
| **6. Bản chốt cuối (6 models Probit Blend)** | Thêm lại `xgboost_v1_p9` (không TE) vào nhóm `Digit-TE v2` | **0.950413** | **0.950382** | **0.94988** | Giảm tương quan sai số nhóm TE, đạt đỉnh CV & Public Score |

*(Ghi chú: Nhóm cũng từng thử nghiệm nhánh `EBM` trong giai đoạn giữa ở phần ML truyền thống, nhưng đã loại khỏi mô hình nộp cuối và gỡ mã nguồn trainer EBM để codebase gọn đúng với 6 mô hình sử dụng thực tế.)*

---

## 8. Hướng dẫn chạy lại toàn bộ Pipeline cuối

Cài đặt thư viện (trong `.venv`):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Kiểm tra schema dữ liệu gốc (tùy chọn):

```powershell
.\.venv\Scripts\python.exe check_data.py
```

Chạy tuần tự **5 bước** huấn luyện 5-fold và tạo file nộp `submissions/submission_final.csv`:

```powershell
# 1. Logistic GLM trên Digit-TE v2
.\.venv\Scripts\python.exe -m ml.scripts.train_glm_digit_te

# 2. LightGBM, XGBoost, CatBoost trên Digit-TE v2
.\.venv\Scripts\python.exe -m ml.scripts.train_digit_te_models

# 3. XGBoost thuần v1 (params_v9) - tạo OOF và dự đoán Test
.\.venv\Scripts\python.exe -m ml.scripts.train_ml_feature_versions --version v1 --model xgboost --params-version params_v9
.\.venv\Scripts\python.exe -m ml.scripts.predict_ml_feature_versions --version v1 --model xgboost --params-version params_v9

# 4. Wide&Deep Periodic TabResNet trên Digit-TE v2
.\.venv\Scripts\python.exe -m dl.scripts.train_tabresnet_digit_te

# 5. Probit Ensemble (6 mô hình) & xuất submissions/submission_final.csv
.\.venv\Scripts\python.exe -m ensemble.ensemble
```
