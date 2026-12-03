cat > branches/LSTM_GridSearch/README.md <<'EOF'
# LSTM Demand Forecasting

The encoder–decoder LSTM predicts the next seven days of unit sales for each
item–store pair using recent sales and known future inputs such as promotions,
prices, and calendar features.

## Setup

Run these commands from the repository root:

```bash
cd branches/LSTM_GridSearch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas pyarrow torch scikit-learn
mkdir -p data_model
```

Save the project's processed `daily_panel.parquet` as
`data_model/daily_panel.parquet`. See the [project README](../../README.md)
for data information.

To rebuild the processed data from the raw release, place `catalog.csv`,
`stores.csv`, `sales.csv`, `discounts_history.csv`, and `price_history.csv`
in `dataset/` within this folder. Then run `python src/prepare_data.py`.
This also generates `data_model/episodes.csv` for episode-level analysis.

## Run the model

Run a small training job to check the setup:

```bash
OUT_DIR=output/lstm_smoke python src/train_lstm.py --smoke
```

Run the full grid search and evaluation:

```bash
python src/train_lstm.py
```

The script uses CUDA if available and falls back to CPU. The smoke run writes
to `output/lstm_smoke/`. The full run writes to `output/lstm/`.

## Outputs

See [`output/lstm/`](output/lstm/) for the training log, test metrics,
predictions, and model checkpoint.
EOF
