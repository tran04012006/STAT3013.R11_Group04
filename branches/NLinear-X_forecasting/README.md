cat > branches/NLinear-X_forecasting/README.md <<'EOF'
# NLinear-X Demand Forecasting

NLinear-X combines recent sales with known future inputs such as planned
promotions, discounts, and calendar features to forecast the next seven days.

## Setup

Run these commands from the repository root:

```bash
cd branches/NLinear-X_forecasting
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas pyarrow scipy torch matplotlib
mkdir -p dataset
```

Place the processed `daily_panel.parquet` and `episodes.csv` in `dataset/`.
The model uses the daily panel for forecasting and the episode file for
promotion-level evaluation. See the [project README](../../README.md) for
data information and the [LSTM setup guide](../LSTM_GridSearch/README.md)
for instructions on rebuilding both inputs from the raw data.

## Run the workflow

```bash
python src/nlinear_x_forecast.py
python src/make_figures.py
```

Run the forecast script before the figure script so that the metrics and
predictions are available.

## Outputs

See [`outputs/final_result.csv`](outputs/final_result.csv) for predictions,
[`outputs/metrics/`](outputs/metrics/) for evaluation tables, and
[`outputs/figures/`](outputs/figures/) for charts.
EOF
