cat > branches/dlinear-forecasting/README.md <<'EOF'
# DLinear Demand Forecasting

DLinear uses past sales to make seven-day forecasts. The notebook separates
the input series into trend and residual components with a moving average,
then forecasts each component with a linear layer.

## Set up the Kaggle notebook

1. Import [`dlinear-retail-demand-forecasting.ipynb`](dlinear-retail-demand-forecasting.ipynb)
   into Kaggle as a notebook.
2. Attach the processed `daily_panel.parquet` as a notebook input.
   See the [project README](../../README.md) for data information.
3. In the cell that writes `config.py`, set `RAW_DATA_PATH` to the path Kaggle
   shows for the attached file. If you run the statistical comparison cells,
   also update the dataset path in that section.
4. Check that the notebook environment has NumPy, pandas, PyArrow,
   scikit-learn, joblib, PyTorch, Matplotlib, and SciPy. If needed, install
   the missing packages before running the model cells.

## Run the notebook

Run the cells in order. The notebook creates Python scripts, preprocesses
the daily panel, builds sliding windows, tunes and trains the model, and
reports daily and weekly forecast metrics.

## Outputs

Generated scripts, checkpoints, and results are saved under
`/kaggle/working/DLinear_Project/`. The notebook uses Kaggle paths in several
cells, so running it in another environment requires updating those paths.
EOF
