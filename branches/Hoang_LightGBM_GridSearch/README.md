cat > branches/CompareModel/README.md <<'EOF'
# Forecasting Model Comparison

This notebook compares the reported test results for DLinear, NLinear-X,
XGBoost, LightGBM, and LSTM.

## Setup

Run these commands from the repository root:

```bash
cd branches/CompareModel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas matplotlib
python -m jupyterlab compare-models.ipynb
```

## Run the comparison

In JupyterLab, select **Run → Run All Cells**. The notebook uses published
results, including CSVs fetched from GitHub, so keep internet access enabled.
The comparison does not require `daily_panel.parquet`.

## Outputs

The notebook displays comparison tables and writes figures to
`comparison_figures/`.
EOF
