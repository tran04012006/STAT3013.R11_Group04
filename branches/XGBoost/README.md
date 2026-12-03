cat > branches/XGBoost/README.md <<'EOF'
# XGBoost Demand Forecasting

This workflow trains XGBoost on engineered sales and promotion features to
forecast daily demand at the item–store level.

## Setup

Run these commands from the repository root:

```bash
cd branches/XGBoost
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas pyarrow xgboost matplotlib
mkdir -p data
```

Save the processed `daily_panel.parquet` as `data/daily_panel.parquet` inside
this folder. See the [project README](../../README.md) for data information.

## Train and evaluate

```bash
python xgboost/xgboost_train.py
python xgboost/evaluate_breakdown.py
```

Run the training script first. The breakdown script uses the saved tuning
results and model checkpoints.

## Outputs

See [`xgboost/outputs/RESULTS.md`](xgboost/outputs/RESULTS.md) for the results
summary. The same output directory contains checkpoints, tuning scores, and
`breakdown_metrics.csv`.
EOF
