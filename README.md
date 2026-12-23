# Hedge-weighted Day-ahead Load Forecasting for Three Layer SHEMS

Supplementary results for the paper "Hedge-weighted Day-ahead Load
Forecasting for Three Layer SHEMS" by Sanyal et al.
(preprint submitted to Elsevier).

## Contents

| File | Description |
|---|---|
| `ensemble_scores.csv` | Per-home scores of 32 models on 47 homes (1,504 rows) |

## Datasets

| Label | Source | Homes |
|---|---|---|
| REFIT | REFIT Electrical Load Measurements | 20 |
| CER | CER Smart Metering Trial (via ISSDA) | 20 |
| OPSD | Open Power System Data, household data | 6 |
| UCI | UCI Individual Household Electric Power Consumption | 1 |

Raw meter readings are not included. Please obtain them from the
original providers under their terms of use.

## Columns

| Column | Meaning |
|---|---|
| `home` | Home identifier |
| `dataset` | Source dataset |
| `model` | Forecasting model or ensemble |
| `R2` | Coefficient of determination |
| `RMSE` | Root mean squared error ([unit]) |
| `MAE` | Mean absolute error ([unit]) |
| `nRMSE` | Normalised RMSE ([definition]) |
| `zMAE` | Scaled MAE ([definition]) |
| `MAPE` | Mean absolute percentage error (%) |
| `sMAPE` | Symmetric mean absolute percentage error (%) |
| `Bias` | Forecast bias ([sign convention and unit]) |

The proposed method is listed as `ENS Hedge`.

## Contact

Sarin Sanyal\
sarinsanyal2005@gmail.com\
Department of Power Engineering\
Jadavpur University
