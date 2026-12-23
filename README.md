# Hedge-Weighted Ensemble Day-Ahead Load Forecasting for a Three-Layer IoT-Based Smart Home Energy Management System

Model code and per-home results for the paper of the same title by
Sanyal et al. (preprint submitted to Elsevier).

## Contents

| File | Description |
|---|---|
| `ensemble_scores.csv` | Per-home scores of 32 models on 47 homes (1,504 rows) |
| `code/load_study.py` | Features, tree models, ARIMA, N-HiTS and Hedge |
| `code/extras_forecast.py` | LSTM baseline, Chronos-Bolt and prediction ranges |
| `code/sarima.py` | Seasonal ARIMA baseline |
| `code/requirements.txt` | Python packages |

## How to run

A GPU is recommended for N-HiTS, the LSTM and Chronos-Bolt.

1. Go to the code folder: `cd code`
2. Install the packages: `pip install -r requirements.txt`
3. Download the datasets and set their paths in the code.
4. Run the models: `python -c "import extras_forecast as X; X.CER_HOMES = 20; X.main()"`
5. Run the seasonal ARIMA: `python sarima.py`

## Datasets

| Label | Source | Homes |
|---|---|---|
| REFIT | REFIT Electrical Load Measurements | 20 |
| CER | CER Smart Metering Trial (via ISSDA) | 20 |
| OPSD | Open Power System Data, household data | 6 |
| UCI | UCI Individual Household Electric Power Consumption | 1 |

Raw meter readings are not included. Please obtain them from the
original providers under their terms of use.

## Columns of `ensemble_scores.csv`

| Column | Meaning |
|---|---|
| `home` | Home identifier |
| `dataset` | Source dataset |
| `model` | Forecasting model or ensemble |
| `R2` | Coefficient of determination |
| `RMSE` | Root mean squared error (kWh/day) |
| `MAE` | Mean absolute error (kWh/day) |
| `nRMSE` | RMSE as a percentage of the mean daily load in the test days |
| `zMAE` | MAE divided by the standard deviation of daily load in the test days |
| `MAPE` | Mean absolute percentage error (%), with the denominator at least 10% of the mean load |
| `sMAPE` | Symmetric mean absolute percentage error (%) |
| `Bias` | Mean of forecast minus actual (kWh/day); positive means over-forecast |

The proposed method is listed as `ENS Hedge`.

## Contact

Sarin Sanyal\
sarinsanyal2005@gmail.com\
Department of Power Engineering\
Jadavpur University
