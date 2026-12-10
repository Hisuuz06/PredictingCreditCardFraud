# Runbook ML

Chạy các lệnh từ thư mục gốc của repo trong Git Bash. Cần có môi trường `.venv` đã cài dependencies, các file `train.csv`, `test.csv`, `sample_submission.csv` trong `data/raw/` và file fold chung `validation/folds.csv`.

```bash
cd /e/ML/PredictingCreditCardFraud
source .venv/Scripts/activate
```

## Train và dự đoán với bộ feature đã chọn

Ví dụ chạy LightGBM với feature `v1` và bộ tham số hiện tại.

```bash
python -m ml.scripts.train_ml_feature_versions --version v1 --model lightgbm --params-version params_v1
python -m ml.scripts.predict_ml_feature_versions --version v1 --model lightgbm --params-version params_v1
```

- `--version` nhận `v1`, `v2` hoặc `all`.
- `--model` nhận `logistic_regression`, `catboost`, `lightgbm`, `xgboost` hoặc `all`.
- `--params-version` nhận các phiên bản từ `params_v1` đến `params_v9` và `params_final`. Xem [model_configs/](model_configs/).

Để chạy cả bốn mô hình trong `params_v1` với cả hai bộ feature:

```bash
python -m ml.scripts.train_ml_feature_versions --version all --model all --params-version params_v1
python -m ml.scripts.predict_ml_feature_versions --version all --model all --params-version params_v1
```

Nếu đã có đủ 5 model và feature pipeline đã lưu, có thể chạy thẳng lệnh predict. Dùng cùng bộ cờ như khi train. Chạy lại cùng cấu hình sẽ ghi đè kết quả tương ứng.

## Thử bộ tham số `params_v2`

Chạy bốn mô hình trên cả hai bộ feature `v1` và `v2` để so với `params_v1` trên cùng 5 fold.

```bash
python -m ml.scripts.train_ml_feature_versions --version all --model all --params-version params_v2
python -m ml.scripts.predict_ml_feature_versions --version all --model all --params-version params_v2
```

## Thử bộ tham số `params_v3`

```bash
python -m ml.scripts.train_ml_feature_versions --version all --model all --params-version params_v3
python -m ml.scripts.predict_ml_feature_versions --version all --model all --params-version params_v3
```

## Thử bộ tham số `params_v4`

Chạy trên cùng 5 fold. Xem mốc đối chiếu của từng mô hình trong [báo cáo siêu tham số](../reports/weekly_reports/pr_for_4_old_model/param_report.md#5-thử-nghiệm-params_v4).

```bash
python -m ml.scripts.train_ml_feature_versions --version all --model all --params-version params_v4
python -m ml.scripts.predict_ml_feature_versions --version all --model all --params-version params_v4
```

## Thử bộ tham số `params_v5`

Chạy từng mô hình trên feature đã chọn và so với `params_v4` trên cùng 5 fold. [Kế hoạch thử nghiệm](../reports/weekly_reports/pr_for_4_old_model/param_report_v4.md#4-quyết-định-cho-lần-chạy-tham-số-tiếp-theo)

```bash
python -m ml.scripts.train_ml_feature_versions --version v2 --model logistic_regression --params-version params_v5
python -m ml.scripts.train_ml_feature_versions --version v1 --model catboost --params-version params_v5
python -m ml.scripts.train_ml_feature_versions --version v1 --model lightgbm --params-version params_v5
python -m ml.scripts.train_ml_feature_versions --version v2 --model xgboost --params-version params_v5
```

```bash
python -m ml.scripts.predict_ml_feature_versions --version v2 --model logistic_regression --params-version params_v5
python -m ml.scripts.predict_ml_feature_versions --version v1 --model catboost --params-version params_v5
python -m ml.scripts.predict_ml_feature_versions --version v1 --model lightgbm --params-version params_v5
python -m ml.scripts.predict_ml_feature_versions --version v2 --model xgboost --params-version params_v5
```

## Thử bộ tham số `params_v6`

Giảm số vòng boosting từ 500 xuống 300, giữ `learning_rate=0.05` và các tham số đã chốt. Đối chiếu trên cùng 5 fold, bắt đầu với XGBoost feature `v2`.

```bash
python -m ml.scripts.train_ml_feature_versions --version v2 --model xgboost --params-version params_v6
python -m ml.scripts.predict_ml_feature_versions --version v2 --model xgboost --params-version params_v6
```

Khi thử CatBoost và LightGBM, dùng `--version v1` với `--model catboost` hoặc `--model lightgbm`.

## Thử bộ tham số `params_v7`

Tăng số vòng boosting từ 500 lên 750. Giữ `learning_rate=0.05` và các tham số đã chốt. So sánh với `params_v4` trên cùng 5 fold.

```bash
python -m ml.scripts.train_ml_feature_versions --version v2 --model xgboost --params-version params_v7
python -m ml.scripts.predict_ml_feature_versions --version v2 --model xgboost --params-version params_v7

python -m ml.scripts.train_ml_feature_versions --version v1 --model catboost --params-version params_v7
python -m ml.scripts.predict_ml_feature_versions --version v1 --model catboost --params-version params_v7

python -m ml.scripts.train_ml_feature_versions --version v1 --model lightgbm --params-version params_v7
python -m ml.scripts.predict_ml_feature_versions --version v1 --model lightgbm --params-version params_v7
```

## Thử bộ tham số `params_v8`

Tăng số vòng boosting từ 750 lên 1.000. Giữ `learning_rate=0.05` và đối chiếu với `params_v7` trên cùng 5 fold.

```bash
python -m ml.scripts.train_ml_feature_versions --version v2 --model xgboost --params-version params_v8
python -m ml.scripts.predict_ml_feature_versions --version v2 --model xgboost --params-version params_v8

python -m ml.scripts.train_ml_feature_versions --version v1 --model catboost --params-version params_v8
python -m ml.scripts.predict_ml_feature_versions --version v1 --model catboost --params-version params_v8

python -m ml.scripts.train_ml_feature_versions --version v1 --model lightgbm --params-version params_v8
python -m ml.scripts.predict_ml_feature_versions --version v1 --model lightgbm --params-version params_v8
```

## `params_v9`

Bộ tham số cho CatBoost, LightGBM và XGBoost dùng cây nông với độ sâu tối đa 2. XGBoost có sẵn early stopping sau 100 vòng trong cấu hình. Ví dụ với XGBoost trên feature `v2`:

```bash
python -m ml.scripts.train_ml_feature_versions --version v2 --model xgboost --params-version params_v9
python -m ml.scripts.predict_ml_feature_versions --version v2 --model xgboost --params-version params_v9
```

Chạy cả ba mô hình trên feature `v1` và `v2`:

```bash
python -m ml.scripts.train_ml_feature_versions --version all --model all --params-version params_v9
python -m ml.scripts.predict_ml_feature_versions --version all --model all --params-version params_v9
```

## `params_final`

Dùng mốc 750 vòng boosting với feature `v1` cho CatBoost và LightGBM, feature `v2` cho XGBoost.

```bash
python -m ml.scripts.train_ml_feature_versions --version v1 --model catboost --params-version params_final
python -m ml.scripts.train_ml_feature_versions --version v1 --model lightgbm --params-version params_final
python -m ml.scripts.train_ml_feature_versions --version v2 --model xgboost --params-version params_final

python -m ml.scripts.predict_ml_feature_versions --version v1 --model catboost --params-version params_final
python -m ml.scripts.predict_ml_feature_versions --version v1 --model lightgbm --params-version params_final
python -m ml.scripts.predict_ml_feature_versions --version v2 --model xgboost --params-version params_final
```

### Early stopping với 50 vòng chờ

Mỗi fold chạy tối đa 750 vòng và dừng sớm nếu ROC AUC trên tập validation không cải thiện trong 50 vòng liên tiếp. Khi dự đoán, truyền cùng giá trị cho `--early-stopping-rounds` để đọc model trong thư mục có hậu tố `_es50`.

```bash
python -m ml.scripts.train_ml_feature_versions --version v1 --model catboost --params-version params_final --early-stopping-rounds 50
python -m ml.scripts.train_ml_feature_versions --version v1 --model lightgbm --params-version params_final --early-stopping-rounds 50
python -m ml.scripts.train_ml_feature_versions --version v2 --model xgboost --params-version params_final --early-stopping-rounds 50

python -m ml.scripts.predict_ml_feature_versions --version v1 --model catboost --params-version params_final --early-stopping-rounds 50
python -m ml.scripts.predict_ml_feature_versions --version v1 --model lightgbm --params-version params_final --early-stopping-rounds 50
python -m ml.scripts.predict_ml_feature_versions --version v2 --model xgboost --params-version params_final --early-stopping-rounds 50
```

## Chạy baseline trên bộ cột gốc

```bash
python -m ml.scripts.train_ml_baselines
python -m ml.scripts.predict_ml_baselines
```

## File kết quả

Kết quả theo bộ feature nằm trong `ml_feature_param/` bên dưới mỗi thư mục ở bảng, ví dụ `evaluation/ml_feature_param/ml_feature_v1_params_v4/`. Dùng `ml_feature_param/ml_feature_v1_params_v4` làm `<run>` trong ví dụ này. Baseline dùng `ml_baseline`.

Nếu model chưa có trong `models/ml_feature_param/`, predict có thể đọc thư mục lần chạy cũ nằm trực tiếp trong `models/`.

Với `params_v1`, predict có thể đọc model cũ trong `models/ml_v1/` hoặc `models/ml_v2/` nếu mô hình đó chưa có file trong thư mục mới. Kết quả predict được ghi theo tên thư mục mới.

| Thư mục | Nội dung |
| --- | --- |
| `models/<run>/` | Model đã fit theo fold và feature pipeline nếu dùng feature `v1` hoặc `v2` |
| `evaluation/<run>/` | AUC từng fold và metadata cấu hình |
| `predictions/oof/<run>/` | Dự đoán OOF để đánh giá hoặc blend |
| `predictions/test/<run>/` | Dự đoán test |
| `submissions/<run>/` | CSV nộp Kaggle |

## Logistic Regression có spline

`v3_linear` chạy bằng script riêng ở thư mục gốc. Lệnh sau dùng cùng cấu hình với lần chạy LR trên fold chung.

```bash
python -u run_lr_oof.py data/raw/ --solver liblinear --class-weight balanced
python make_submission.py lr_v3_linear
```

Script train ghi `lr_v3_linear.csv` vào `predictions/oof/` và `predictions/test/`, đồng thời ghi `lr_v3_linear.json` vào `predictions/meta/`. Lệnh thứ hai tạo `submission_lr_v3_linear.csv` ở thư mục gốc để nộp LR riêng.
