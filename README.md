# Retail Promotion Analysis and Demand Forecasting

**STAT3013.R11.CTTT — Group 04**

This project analyzes how daily unit sales change before, during, and after promotions for Food and Household products. It also compares five models for forecasting daily unit sales over a seven-day horizon: DLinear, NLinear-X, XGBoost, LightGBM, and LSTM.

## Dataset and Demo Video

| Resource | Link |
| --- | --- |
| Processed dataset (`daily_panel.parquet`) | [Open the Google Drive folder and download `daily_panel.parquet`](https://drive.google.com/file/d/1D8JBzTbU9yzAqxalDLiYTjlyrL8WgRJ9/view?usp=drive_link) |
| Original retail dataset | [Retail Sales Forecasting Data on Kaggle](https://www.kaggle.com/datasets/svizor/retail-sales-forecasting-data) |
| Project demo video | [Watch the 15-minute demo video on Google Drive](https://drive.google.com/file/d/1oxmAh2gEO-C64xHwtd5AuVFHKyqwPL-z/view?usp=sharing) |

The processed `daily_panel.parquet` contains daily observations for each item and store, including units sold, product category, promotion phase, discount depth, and the train, validation, or test split. Workflows that analyze individual promotion and placebo episodes also use `episodes.csv`. The data preparation instructions below explain how to generate it from the original dataset.

## Environment Requirements

| Workflow | Requirements |
| --- | --- |
| Clone the repository | Git |
| Compare published model results | Python 3, JupyterLab, NumPy, pandas, Matplotlib, and internet access to load result CSVs from GitHub. A CPU is sufficient. |
| Prepare the processed dataset | Python 3, NumPy, pandas, and PyArrow |
| Train models or run promotion analysis | Python 3 and the packages listed in the relevant workflow README. DLinear is documented for Kaggle. LightGBM provides a `requirements.txt` file. |

## Get the Repository

```bash
git clone --branch main https://github.com/tran04012006/STAT3013.R11_Group04.git
cd STAT3013.R11_Group04
```

## Reproduce the Model Comparison

The notebook uses published test results, so you can run it without downloading `daily_panel.parquet` or retraining any model.

From the repository root, run:

```bash
cd branches/CompareModel
python -m venv .venv
```

Activate the virtual environment. On macOS or Linux, run:

```bash
source .venv/bin/activate
```

On Windows PowerShell, run:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the notebook dependencies and open it:

```bash
python -m pip install jupyterlab numpy pandas matplotlib
python -m jupyterlab compare-models.ipynb
```

In the first notebook cell, set `BASE` to the current repository URL:

```python
BASE = "https://raw.githubusercontent.com/tran04012006/STAT3013.R11_Group04"
```

Select **Run → Run All Cells**. The notebook reads published metrics for NLinear-X, XGBoost, LightGBM, and LSTM from GitHub. It reads the NLinear-X metrics from the `nlinear_forecasting` branch and uses DLinear metrics recorded directly in the notebook. The generated tables and figures are saved to `branches/CompareModel/comparison_figures/`.

## Prepare the Data for Training and Analysis

Download `daily_panel.parquet` from the Google Drive folder above and place it at the path listed for your workflow. If your workflow also requires `episodes.csv`, or if you want to rebuild the entire processed dataset, follow these steps:

1. Download the original dataset from Kaggle. Place `catalog.csv`, `stores.csv`, `sales.csv`, `discounts_history.csv`, and `price_history.csv` in `branches/LSTM_GridSearch/dataset/`.
2. From the repository root, install the preprocessing dependencies and run the preparation script:

   ```bash
   python -m pip install numpy pandas pyarrow
   python branches/LSTM_GridSearch/src/prepare_data.py
   ```

3. The script generates `daily_panel.parquet`, `episodes.csv`, and `group_day.csv` in `branches/LSTM_GridSearch/data_model/`. Copy the required files to the workflow folder.

## Train Models or Run Promotion Analysis

Input paths in this table are relative to each workflow folder. Open the linked README for dependency installation and execution instructions.

| Workflow | Entry point | Required processed inputs |
| --- | --- | --- |
| [DLinear](branches/dlinear-forecasting/README.md) | `dlinear-retail-demand-forecasting.ipynb` | Attach `daily_panel.parquet` in Kaggle and set `RAW_DATA_PATH` in the cell that creates `config.py`. |
| [NLinear-X](branches/NLinear-X_forecasting/README.md) | `python src/nlinear_x_forecast.py` | `dataset/daily_panel.parquet` and `dataset/episodes.csv` |
| [XGBoost](branches/XGBoost/README.md) | `python xgboost/xgboost_train.py` | `data/daily_panel.parquet` |
| [LightGBM](branches/Hoang_LightGBM_GridSearch/README.md) | Run the LightGBM commands below. | `data/daily_panel.parquet` |
| [LSTM](branches/LSTM_GridSearch/README.md) | `python src/train_lstm.py` | `data_model/daily_panel.parquet` |
| [Promotion Analysis and SEM](branches/regression-sem/README.md) | Run the analysis scripts listed in the workflow README. | `data/daily_panel.parquet` and `data/episodes.csv` |

### LightGBM

Place the processed dataset at `branches/Hoang_LightGBM_GridSearch/data/daily_panel.parquet`. Then run the following commands from the repository root:

```bash
cd branches/Hoang_LightGBM_GridSearch
python -m pip install -r requirements.txt
python 1_model/src/01_build_features.py
python 1_model/src/02_tune.py A_no_promo
python 1_model/src/02_tune.py B_full_future
python 1_model/src/03_train_eval.py
python 1_model/src/04_evaluate.py
```

The pipeline builds `data/features.parquet`, tunes both feature sets on the validation split, trains the selected configurations, and evaluates the predictions. See `1_model/tables/` for evaluation results and `1_model/predictions/` for predictions.

## License

No software license is currently declared on the `main` branch. Dataset access and reuse are subject to the dataset provider’s terms.
