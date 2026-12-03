cat > branches/Hoang_LightGBM_GridSearch/README.md <<'EOF'
# LightGBM Demand Forecasting

This workflow forecasts daily unit sales seven days ahead. It compares feature
sets that use sales history, past promotions, and planned promotions and prices.

## Setup

Run these commands from the repository root:

```bash
cd branches/Hoang_LightGBM_GridSearch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
```

Get the processed `daily_panel.parquet` using the data information in the
[project README](../../README.md). Save it as `data/daily_panel.parquet`
inside this folder.

## Run the pipeline

```bash
python 1_model/src/01_build_features.py
python 1_model/src/02_tune.py
python 1_model/src/03_train_eval.py
python 1_model/src/04_evaluate.py
```

These scripts build the feature table, tune the Tweedie model on the validation
split, train the selected configurations, and evaluate the predictions.
To reproduce the original objective pilot, run
`python 1_model/src/00_pilot_objective.py` after feature engineering.

## Outputs

The feature table is written to `data/features.parquet`. See
[`1_model/tables/`](1_model/tables/) for evaluation tables and
[`1_model/predictions/`](1_model/predictions/) for predictions.
EOF
