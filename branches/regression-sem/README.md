cat > branches/regression-sem/README.md <<'EOF'
# Promotion Analysis: Regression and SEM

This workflow analyzes sales before, during, and after promotions. It uses
hypothesis tests, daily and episode-level regressions, and structural
equation modeling (SEM) to study sales lift and post-promotion changes.

## Setup

Run these commands from the repository root:

```bash
cd branches/regression-sem
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas pyarrow scipy statsmodels semopy matplotlib
mkdir -p data
```

Place the processed files in `data/`:

- `daily_panel.parquet` for the daily regression.
- `episodes.csv` for hypothesis tests, episode-level regression, and SEM.

See the [project README](../../README.md) for data information and the
[LSTM setup guide](../LSTM_GridSearch/README.md) for instructions on
rebuilding both files from the raw data.

## Run the analyses

```bash
python regression_sem/inferential_tests.py
python regression_sem/regression_analysis.py
python regression_sem/regression_episodes.py
python regression_sem/sem_analysis.py
```

## Outputs

Tables, figures, and logs are written to `regression_sem/outputs/`.
See [`regression_sem/outputs/RESULTS.md`](regression_sem/outputs/RESULTS.md)
for the results summary.
EOF
