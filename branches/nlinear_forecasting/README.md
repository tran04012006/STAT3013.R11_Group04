cat > branches/nlinear_forecasting/README.md <<'EOF'
# NLinear Forecasting Experiments

This folder contains the NLinear experiments under `NLinear_Tien/`.
The workflow compares a history-based NLinear model with an extension that
uses known future inputs.

## Setup

Run these commands from the repository root:

```bash
cd branches/nlinear_forecasting
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas pyarrow scipy torch
mkdir -p dataset
```

Place the processed `daily_panel.parquet` and `episodes.csv` in `dataset/`.
See the [project README](../../README.md) for data information and the
[LSTM setup guide](../LSTM_GridSearch/README.md) for instructions on
rebuilding both files from the raw data.

## Run the experiments

To check the setup with a reduced tuning grid:

```bash
python NLinear_Tien/src/nlinear_forecast.py \
  --data-dir dataset --out-dir quick-output --quick
```

To run the full experiment:

```bash
python NLinear_Tien/src/nlinear_forecast.py --data-dir dataset
```

## Outputs

The full run writes predictions, evaluation tables, and models to
[`NLinear_Tien/outputs/`](NLinear_Tien/outputs/). The quick run writes to
`quick-output/`.
EOF
