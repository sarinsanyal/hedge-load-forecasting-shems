import os, pickle, warnings
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tqdm.auto import tqdm
import load_study as L
warnings.filterwarnings('ignore')

def sarima_home(F, order=(1, 0, 1), seasonal=(1, 0, 1, 7)):
    """Weekly-seasonal ARIMA, same rolling origin as the other models (refit per fold, one-step-ahead)."""
    y = F['y']
    valid = np.where(~np.isnan(y) & (np.arange(len(y)) >= L.WARMUP))[0]
    pred = np.full(len(y), np.nan)
    for te in F['blocks']:
        end = valid[valid < te[0]][-1]
        try:
            fit = SARIMAX(y[:end + 1], order=order, seasonal_order=seasonal, trend='c').fit(disp=False)
            pred[te] = fit.apply(y[:te[-1] + 1]).fittedvalues[te]
        except Exception:
            pred[te] = F['preds']['ARIMA'][te]            # fall back to the plain ARIMA if a fit fails
    return np.clip(pred, 0, None)

S = pd.read_csv('ensemble_scores.csv')
RM = S.pivot(index='home', columns='model', values='RMSE')
R2 = S.pivot(index='home', columns='model', values='R2')
ds = S.drop_duplicates('home').set_index('home')['dataset']

out = {}
for h in tqdm(RM.index, desc='SARIMA'):
    F = pickle.load(open(f'preds_{h}.pkl', 'rb'))
    cache = f'preds_sarima_{h}.pkl'
    p = pd.read_pickle(cache) if os.path.exists(cache) else sarima_home(F)
    if not os.path.exists(cache):
        pd.to_pickle(p, cache)
    y, q = F['y'][F['rows']], p[F['rows']]
    out[h] = dict(RMSE=np.sqrt(np.mean((q - y) ** 2)), R2=r2_score(y, q))
sar = pd.DataFrame(out).T
RM['SARIMA'], R2['SARIMA'] = sar['RMSE'], sar['R2']

print(f"median R2: SARIMA {R2['SARIMA'].median():.3f} | ARIMA {R2['ARIMA'].median():.3f} | Hedge {R2['ENS Hedge'].median():.3f}")
print(f"median RMSE: SARIMA {RM['SARIMA'].median():.3f} | ARIMA {RM['ARIMA'].median():.3f} | Hedge {RM['ENS Hedge'].median():.3f}")
for a, b in [('ENS Hedge', 'SARIMA'), ('SARIMA', 'ARIMA'), ('ENS Hedge', 'Naive 7d'), ('ENS Hedge', 'Mean 4 wk')]:
    g, p = L.compare(RM, a, b)
    print(f"{a} vs {b}: median RMSE gain {g:+.2f}%, p = {p:.4f}, {a} better in {int((RM[a] < RM[b]).sum())}/{len(RM)} homes")
print("SARIMA gain over ARIMA by dataset (%):")
print((100 * (1 - RM['SARIMA'] / RM['ARIMA'])).groupby(ds).median().round(2).to_string())