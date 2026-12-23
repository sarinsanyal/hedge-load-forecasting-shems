"""
REFIT / UCI / OPSD (/ CER) load study: trees + ARIMA + global neural players, Hedge ensembles.
STAGE 1  (slow, cached): rolling-origin daily forecasts per home (trees, ARIMA, SVR, Ridge).
STAGE 1b (slow, cached): ONE global N-HiTS-lite network per dataset, with Home_ID embedding.
STAGE 2  (fast)        : ensembles (mean, NNLS, Shapley, Banzhaf, Nash, Hedge) + ablations.
STAGE 3                : across-homes statistics and matplotlib plots.
Delete preds_House_*.pkl if you change the tree features or models. Delete preds_nn_*.pkl if you change NN_*.
"""
# =============================================================================
# 0. IMPORTS
# =============================================================================
import os, re, glob, time, warnings, pickle, itertools
from math import factorial
import numpy as np, pandas as pd, requests
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as TF
from tqdm.auto import tqdm
from dateutil.easter import easter
from scipy.optimize import nnls, minimize
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.metrics import r2_score
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from statsmodels.tsa.arima.model import ARIMA
try:
    from scipy.interpolate import make_smoothing_spline      # needs scipy >= 1.10
    HAVE_SPL = True
except Exception:
    HAVE_SPL = False
warnings.filterwarnings('ignore'); np.random.seed(42)

# =============================================================================
# 1. CONFIG
# =============================================================================
REFIT_DIR    = '/kaggle/input/datasets/kyleahmurphy/uk-electrical-load'   # folder with House_1.csv ...
HOMES        = [h for h in range(1, 22) if h != 14]
DETAIL_HOMES = ('House_21', 'UCI_France', 'OPSD_residential5')    # homes that also get detail plots
PATH_UCI  = '/kaggle/input/datasets/sarinsanyal/uci-household-1min/uci_household_1min.csv'
PATH_OPSD = '/kaggle/input/datasets/sarinsanyal/15min-household-data/household_data_15min_singleindex.csv'
RUN_DATASETS = ['REFIT', 'UCI', 'OPSD']
PV_HOMES     = (11, 21)                    # meter already includes real solar panels

# models
TREE_MODELS    = ['LightGBM', 'CatBoost', 'ExtraTrees', 'RandomForest']
BENCHMARKS     = ['ARIMA', 'SVR', 'Ridge']                  # for comparison with Shi et al. (2018)
NEURAL         = ['NHiTS']                                  # extras_forecast adds 'Chronos'
PLAYERS        = ['Trees', 'ARIMA', 'NHiTS']                 # the "players" of the ensemble game
USE_PRED_CACHE = True

# recency ideas
USE_RECENT_FEATS = True
MAIN_HALF_LIFE   = 90                      # days; None = equal weights
HL_SWEEP         = [30, 180]
RUN_ABLATIONS    = True
SPIKE_Q          = 0.95

# rolling-origin test
INIT_FRAC, STEP = 0.5, 28
MIN_DAY_COV, WARMUP = 0.80, 28
AWAY_RATIO, EVENT_Q = 0.5, 0.85
ZONES = {'Night': (0, 6), 'Morning': (6, 12), 'Afternoon': (12, 18), 'Evening': (18, 24)}

# weather (test days get forecast-style noise)
WX_NOISE, WX_NOISE_T, WX_NOISE_RAD, WX_NOISE_CLOUD = True, 1.5, 0.25, 15.0
SPL_LAM = 3000

# ensemble study
MIN_HISTORY_FOLDS = 2
HEDGE_ETA, HEDGE_DECAY = 0.5, 0.98         # fixed in advance, never tuned on test days

LGB = dict(n_estimators=500, learning_rate=0.02, num_leaves=8, min_child_samples=20, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, random_state=42, verbose=-1)

# global neural model (N-HiTS-lite + Home_ID)
NN_LOOKBACK   = 28
NN_GRID_DAYS  = 28
NN_SEEDS      = 3
NN_EPOCHS, NN_BATCH, NN_LR, NN_WD = 25, 512, 3e-3, 1e-3
NN_HIDDEN, NN_EMB, NN_DROPOUT = 128, 4, 0.1
NN_POOLS      = (1, 3, 7)
NN_MIN_SAMPLES = 300
DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NN_LOSS = []

# =============================================================================
# 2. DATA LOADING
# =============================================================================
def load_refit(num, path):
    """REFIT aggregate power (W, 8 s) -> kWh per 15 min. Cached as a pickle."""
    cache = f'e15_House_{num}.pkl'
    if os.path.exists(cache):
        e15 = pd.read_pickle(cache)
    else:
        print(f"    reading House_{num} CSV (slow, first time only)...", flush=True)
        h = pd.read_csv(path, usecols=['Time', 'Aggregate'], parse_dates=['Time'], index_col='Time').sort_index()
        a = h['Aggregate'].astype('float32')
        a[(a <= 0) | (a > 20000)] = np.nan                       # REFIT fills outages with 0 -> missing
        e15 = (a.resample('15min').mean() * 0.25 / 1000).astype('float64')
        e15.to_pickle(cache)
    e15 = e15.copy()
    run = e15.ne(e15.shift()).cumsum()
    e15[e15.groupby(run).transform('size') >= 12] = np.nan       # 3 h of identical readings = stuck sensor
    return dict(num=num, name=f'House_{num}', dataset='REFIT', e15=e15, spd=96, sph=4, cc='UK',
                lat=52.77, lon=-1.2, tz='Europe/London', summer=720, cache='weather_refit.csv',
                wx=('2013-01-01', '2015-12-31'), has_pv=num in PV_HOMES)

def load_weather(ds, idx):
    """Daily weather from Open-Meteo (cached)."""
    if os.path.exists(ds['cache']):
        h = pd.read_csv(ds['cache'], parse_dates=['time'], index_col='time')
    else:
        try:
            r = requests.get('https://archive-api.open-meteo.com/v1/archive', timeout=180, params=dict(
                latitude=ds['lat'], longitude=ds['lon'], start_date=ds['wx'][0], end_date=ds['wx'][1],
                timezone=ds['tz'],
                hourly='temperature_2m,relative_humidity_2m,shortwave_radiation,cloud_cover,precipitation'))
            r.raise_for_status()
            h = pd.DataFrame(r.json()['hourly']); h['time'] = pd.to_datetime(h['time']); h = h.set_index('time')
            h.to_csv(ds['cache'])
        except Exception as ex:
            raise SystemExit(f"Weather download failed ({ex}). Turn internet on or upload '{ds['cache']}'.")
    g = h.resample('D')
    W = pd.DataFrame({'t_mean': g['temperature_2m'].mean(), 't_min': g['temperature_2m'].min(),
                      't_max': g['temperature_2m'].max(), 'rh_mean': g['relative_humidity_2m'].mean(),
                      'rad_kwh_m2': g['shortwave_radiation'].sum() / 1000, 'cloud_mean': g['cloud_cover'].mean(),
                      'precip_mm': g['precipitation'].sum()}).reindex(idx)
    W['t_range'] = W['t_max'] - W['t_min']
    W['hdd'] = (18 - W['t_mean']).clip(lower=0)
    return W

def find_home_files():
    paths = {}
    for f in glob.glob(os.path.join(REFIT_DIR, '**', '*.csv'), recursive=True):
        m = re.search(r'House_?(\d+)', os.path.basename(f))
        if m and int(m.group(1)) in HOMES:
            paths[int(m.group(1))] = f
    return paths

def drop_copied_days(e15, spd, tol_frac=0.02, share=0.5, min_big=3):
    """Blank out days where most big steps repeat the same step 7 days earlier (copied or filled data)."""
    step = 1440 // spd
    idx = pd.date_range(e15.index.min().normalize(), e15.index.max().normalize(), freq='D')
    df = pd.DataFrame({'v': e15.values, 'd': e15.index.normalize(), 's': (e15.index.hour * 60 + e15.index.minute) // step})
    M = df.groupby(['d', 's'])['v'].mean().unstack().reindex(index=idx, columns=range(spd))
    a, b = M.values, M.shift(7).values
    thr = np.nanquantile(a, 0.9)
    big = np.isfinite(a) & np.isfinite(b) & (a > thr)
    same = big & (np.abs(a - b) < tol_frac * thr)
    n_big = big.sum(axis=1)
    bad = (n_big >= min_big) & (same.sum(axis=1) >= share * np.maximum(n_big, 1))
    if bad.any():
        print(f"    copied-data check: {int(bad.sum())} days blanked")
        e15 = e15.copy()
        e15[np.isin(e15.index.normalize(), idx[bad])] = np.nan
    return e15

def make_ds(dataset, home, e15, spd, lat, lon, tz, cc, summer, cache, wx):
    """Every dataset loader ends here. e15 = load per native step (kWh), indexed by LOCAL naive time."""
    return dict(name=f'{dataset}_{home}', dataset=dataset, e15=drop_copied_days(e15, spd), spd=spd, sph=spd // 24,
                lat=lat, lon=lon, tz=tz, cc=cc, summer=summer, cache=cache, wx=wx, has_pv=False)

def refit_homes():
    paths = find_home_files()
    for h in HOMES:
        if h in paths:
            yield load_refit(h, paths[h])               # no copy check here, so the cached forecasts stay valid

def uci_homes():
    print("reading UCI file...", flush=True)
    u = pd.read_csv(PATH_UCI, parse_dates=['timestamp'], index_col='timestamp').sort_index()
    e15 = u['energy_kwh'].resample('15min').sum(min_count=15)
    yield make_ds('UCI', 'France', e15, 96, 48.78, 2.29, 'Europe/Paris', 'FR', 705,
                  'weather_uci.csv', ('2006-12-01', '2010-11-30'))

def opsd_homes():
    print("reading OPSD file...", flush=True)
    raw = pd.read_csv(PATH_OPSD, parse_dates=['utc_timestamp'], index_col='utc_timestamp', low_memory=False).sort_index()
    for col in [c for c in raw.columns if c.startswith('DE_KN_residential') and c.endswith('_grid_import')]:
        s = raw[col].interpolate(method='time', limit=4, limit_direction='forward')
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq='15min', tz=s.index.tz)).diff()   # meter -> kWh per step
        s[(s < 0) | (s > 2.0)] = np.nan
        s.index = s.index.tz_convert('Europe/Berlin').tz_localize(None)
        s = s.groupby(level=0).mean()                                                                     # clock-change duplicates
        yield make_ds('OPSD', col.split('_')[2], s, 96, 47.7, 9.2, 'Europe/Berlin', 'DE', 725,
                      'weather_opsd.csv', ('2014-12-01', '2019-05-31'))

def iter_homes():
    if 'REFIT' in RUN_DATASETS: yield from refit_homes()
    if 'UCI' in RUN_DATASETS:   yield from uci_homes()
    if 'OPSD' in RUN_DATASETS:  yield from opsd_homes()

def holidays_for(cc, years):
    if cc == 'UK':
        return holidays_uk(years)
    fixed = {'FR': [(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)],
             'DE': [(1, 1), (1, 6), (5, 1), (10, 3), (11, 1), (12, 25), (12, 26)],
             'CH': [(1, 1), (8, 1), (12, 25), (12, 26)]}[cc]
    offsets = {'FR': (1, 39, 50), 'DE': (-2, 1, 39, 50, 60), 'CH': (-2, 1, 39, 50)}[cc]
    out = set()
    for y in years:
        ea = pd.Timestamp(easter(int(y)))
        out.update(pd.Timestamp(int(y), m, d) for m, d in fixed)
        out.update(ea + pd.Timedelta(days=o) for o in offsets)
    return pd.DatetimeIndex(sorted(out))

# =============================================================================
# 3. DAILY TABLES (everything at day level)
# =============================================================================
def daily_total(e15, spd):
    idx = pd.date_range(e15.index.min().normalize(), e15.index.max().normalize(), freq='D')
    g = e15.resample('D')
    tot = (g.mean() * spd).reindex(idx).where(g.count().reindex(idx).fillna(0) >= MIN_DAY_COV * spd)
    return idx, tot

def zone_tables(e15, idx, sph):
    """Zone kWh per day, and the daily peak of a 3-step rolling minimum (a 'sustained load' signal)."""
    sus = e15.rolling(3).min()
    zone_load, zone_sus = {}, {}
    for z, (a, b) in ZONES.items():
        m = (e15.index.hour >= a) & (e15.index.hour < b)
        n_steps = (b - a) * sph
        gz = e15[m].resample('D')
        zone_load[z] = (gz.mean() * n_steps).where(gz.count() >= 0.75 * n_steps).reindex(idx)
        zone_sus[z] = sus[m].resample('D').max().reindex(idx)
    day_sus = sus.resample('D').max().reindex(idx)
    return zone_load, zone_sus, day_sus

def event_series(zone_sus, day_sus, tot, fit_mask):
    """1 on days where sustained load is above the 85th percentile of the initial training period."""
    EV = {}
    for k, s in {'Day': day_sus, 'Morning': zone_sus['Morning'], 'Evening': zone_sus['Evening']}.items():
        thr = s[fit_mask].quantile(EVENT_Q)
        EV[k] = (s > thr).astype(float).where(s.notna() & tot.notna())
    return EV

def recent_tables(e15, idx, tot, fit_mask):
    """Daily peak step, and the number of spike steps (above SPIKE_Q of the initial training period)."""
    train_end = idx[fit_mask][-1] + pd.Timedelta(days=1)
    thr = e15[e15.index < train_end].quantile(SPIKE_Q)
    peak = e15.resample('D').max().reindex(idx).where(tot.notna())
    count = (e15 > thr).resample('D').sum().reindex(idx).where(tot.notna())
    return peak, count

def spline_spike_series(e15, idx, spd):
    """Per day: fit a smooth baseline curve, then measure how much load sits above it (spikes)."""
    if not HAVE_SPL:
        nan = pd.Series(np.nan, index=idx)
        return {'spl_excess': nan, 'spl_peak': nan.copy()}
    step = 1440 // spd
    df = pd.DataFrame({'v': e15.values, 'd': e15.index.normalize(), 's': (e15.index.hour * 60 + e15.index.minute) // step})
    M = df.groupby(['d', 's'])['v'].mean().unstack().reindex(index=idx, columns=range(spd)).values
    steps = np.arange(spd, dtype=float) * (96 / spd)
    excess, peak = np.full(len(idx), np.nan), np.full(len(idx), np.nan)
    for i, row in enumerate(tqdm(M, desc='spline days', leave=False)):
        ok = ~np.isnan(row)
        if ok.sum() < 0.73 * spd:
            continue
        x, yy, w = steps[ok], row[ok], np.ones(ok.sum())
        try:
            for _ in range(2):
                curve = make_smoothing_spline(x, yy, w=w, lam=SPL_LAM)
                resid = yy - curve(x)
                mad = 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-6
                w = np.where(resid > 2 * mad, 0.05, 1.0)
        except Exception:
            continue
        above = np.clip(resid, 0, None)
        excess[i], peak[i] = above.sum() * spd / ok.sum(), above.max()
    return {'spl_excess': pd.Series(excess, index=idx), 'spl_peak': pd.Series(peak, index=idx)}

# =============================================================================
# 4. FEATURES (every feature uses only data from before the forecast day)
# =============================================================================
def first_monday(y, m):
    d = pd.Timestamp(y, m, 1)
    return d + pd.Timedelta(days=(0 - d.dayofweek) % 7)

def last_monday(y, m):
    d = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
    return d - pd.Timedelta(days=d.dayofweek)

def holidays_uk(years):
    out = set()
    for y in years:
        y = int(y); ea = pd.Timestamp(easter(y))
        for m, d in [(1, 1), (12, 25), (12, 26)]:
            out.add(pd.Timestamp(y, m, d))
        for off in (-2, 1):
            out.add(ea + pd.Timedelta(days=off))
        out.update([first_monday(y, 5), last_monday(y, 5), last_monday(y, 8)])
    return pd.DatetimeIndex(sorted(out))

def daylight_hours(doy, lat):
    decl = np.radians(23.44) * np.sin(2 * np.pi * (doy - 81) / 365.0)
    x = np.clip(-np.tan(np.radians(lat)) * np.tan(decl), -1, 1)
    return 24 / np.pi * np.arccos(x)

def calendar_features(idx, ds):
    dow, mon = np.asarray(idx.dayofweek), np.asarray(idx.month)
    md = np.asarray(idx.month * 100 + idx.day)
    hol = holidays_for(ds['cc'], range(idx.year.min() - 1, idx.year.max() + 2))
    is_h = np.asarray(idx.isin(hol))
    next_h = np.asarray((idx + pd.Timedelta(days=1)).isin(hol))
    prev_h = np.asarray((idx - pd.Timedelta(days=1)).isin(hol))
    return pd.DataFrame({
        'dow_sin': np.sin(2 * np.pi * dow / 7), 'dow_cos': np.cos(2 * np.pi * dow / 7),
        'month_sin': np.sin(2 * np.pi * mon / 12), 'month_cos': np.cos(2 * np.pi * mon / 12),
        'is_weekend': (dow >= 5).astype(float), 'is_holiday': is_h.astype(float),
        'day_before_holiday': (next_h & ~is_h).astype(float),
        'day_after_holiday': (prev_h & ~is_h).astype(float),
        'is_bridge_day': ((((dow == 0) & next_h) | ((dow == 4) & prev_h)) & ~is_h).astype(float),
        'is_xmas_week': ((md >= 1224) | (md <= 101)).astype(float),
        'is_summer_vac': ((md >= ds['summer']) & (md <= 901)).astype(float),
        'daylight_hours': daylight_hours(np.asarray(idx.dayofyear), ds['lat'])}, index=idx)

def history_features(tot, fit_mask):
    """Lags, rolling statistics and 'was the home away?' features of the daily total."""
    y, H = tot, pd.DataFrame(index=tot.index)
    for k in (1, 2, 7, 14):
        H[f'lag_{k}d'] = y.shift(k)
    H['mean_7d'] = y.shift(1).rolling(7, min_periods=3).mean()
    H['mean_28d'] = y.shift(1).rolling(28, min_periods=10).mean()
    H['med_7d'] = y.shift(1).rolling(7, min_periods=3).median()
    H['std_7d'] = y.shift(1).rolling(7, min_periods=3).std()
    H['max_28d'] = y.shift(1).rolling(28, min_periods=10).max()
    H['mean_4w_wkday'] = pd.concat([y.shift(k) for k in (7, 14, 21, 28)], axis=1).mean(axis=1)
    H['level_ratio'] = (H['mean_7d'] / (H['mean_28d'] + 1e-6)).clip(0.2, 5)
    normal = float(tot[fit_mask].median())
    away_prev = (tot < AWAY_RATIO * normal).astype(int).shift(1).fillna(0)
    H['away_yday'] = away_prev
    H['away_streak'] = away_prev.groupby((away_prev == 0).cumsum()).cumsum()
    H['away_frac_14d'] = away_prev.rolling(14, min_periods=1).mean()
    return H

def recent_features(tot, peak, count):
    """What happened in the last 3 / 7 days, and on this weekday in recent weeks."""
    y, R = tot, pd.DataFrame(index=tot.index)
    R['max_3d'] = y.shift(1).rolling(3, min_periods=2).max()
    R['max_7d'] = y.shift(1).rolling(7, min_periods=3).max()
    R['max_wkday_4w'] = pd.concat([y.shift(k) for k in (7, 14, 21, 28)], axis=1).max(axis=1)
    R['peak_3d_max'] = peak.shift(1).rolling(3, min_periods=2).max()
    R['peak_7d_max'] = peak.shift(1).rolling(7, min_periods=3).max()
    R['peak_lastwk'] = peak.shift(7)
    R['spikes_3d'] = count.shift(1).rolling(3, min_periods=2).sum()
    R['spikes_7d'] = count.shift(1).rolling(7, min_periods=3).sum()
    R['spikes_lastwk'] = count.shift(7)
    return R

def event_features(EV):
    cols = {}
    for k, s in EV.items():
        cols[f'ev_{k}_lastwk'] = s.shift(7)
        cols[f'ev_{k}_r7'] = s.shift(1).rolling(7, min_periods=3).mean()
        cols[f'ev_{k}_r28'] = s.shift(1).rolling(28, min_periods=10).mean()
    return pd.DataFrame(cols)

def zone_features(ZL):
    cols = {}
    for z, s in ZL.items():
        cols[f'{z}_lag1d'], cols[f'{z}_lag7d'] = s.shift(1), s.shift(7)
        cols[f'{z}_mean4w'] = pd.concat([s.shift(k) for k in (7, 14, 21, 28)], axis=1).mean(axis=1)
    return pd.DataFrame(cols)

def spline_features(SPL):
    cols = {}
    for k, s in SPL.items():
        cols[f'{k}_lag1d'], cols[f'{k}_lag7d'] = s.shift(1), s.shift(7)
        cols[f'{k}_mean7d'] = s.shift(1).rolling(7, min_periods=3).mean()
    return pd.DataFrame(cols)

WX_TODAY = ['t_mean', 't_min', 't_max', 't_range', 'rh_mean', 'rad_kwh_m2', 'cloud_mean', 'precip_mm', 'hdd']

def weather_features(W):
    X = W[WX_TODAY].copy()
    X['t_change'] = W['t_mean'] - W['t_mean'].shift(1)
    X['t_mean_yday'] = W['t_mean'].shift(1)
    X['t_mean_3d'] = W['t_mean'].shift(1).rolling(3, min_periods=1).mean()
    X['hdd_3d'] = W['hdd'].shift(1).rolling(3, min_periods=1).mean()
    X['rad_3d'] = W['rad_kwh_m2'].shift(1).rolling(3, min_periods=1).mean()
    return X

def add_forecast_noise(D):
    """Test-time copy of the features: today's weather gets forecast-style error."""
    Dn = D.copy()
    if not WX_NOISE:
        return Dn
    r = np.random.default_rng(7); n = len(D)
    dt = r.normal(0, WX_NOISE_T, n)
    for c in ('t_mean', 't_min', 't_max', 't_change'):
        Dn[c] = D[c] + dt
    Dn['hdd'] = (18 - Dn['t_mean']).clip(lower=0)
    Dn['rad_kwh_m2'] = (D['rad_kwh_m2'] * (1 + r.normal(0, WX_NOISE_RAD, n))).clip(lower=0)
    Dn['cloud_mean'] = (D['cloud_mean'] + r.normal(0, WX_NOISE_CLOUD, n)).clip(0, 100)
    return Dn

def build_features(ds, idx, tot, ZL, EV, SPL, W, fit_mask, recent):
    """Returns clean features, noisy-weather features, and the column groups."""
    base = pd.concat([calendar_features(idx, ds), history_features(tot, fit_mask),
                      event_features(EV), zone_features(ZL)], axis=1)
    spl, wx = spline_features(SPL), weather_features(W)
    D = pd.concat([base, recent, spl, wx], axis=1)
    groups = dict(base=list(base.columns), recent=list(recent.columns),
                  spline=list(spl.columns), weather=list(wx.columns))
    return D, add_forecast_noise(D), groups

# =============================================================================
# 5. MEMBER MODELS (trees, SVR, Ridge, ARIMA)
# =============================================================================
def make_tree(kind):
    if kind == 'LightGBM':
        return LGBMRegressor(**LGB)
    if kind == 'CatBoost':
        return CatBoostRegressor(iterations=400, learning_rate=0.04, depth=4, l2_leaf_reg=10,
                                 random_seed=42, verbose=False)
    if kind == 'ExtraTrees':
        return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=42)
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=42)

def make_temp_spline():
    """Smooth load-vs-temperature curve (plus weekend), fitted on training days only."""
    return make_pipeline(ColumnTransformer([('t', SplineTransformer(n_knots=6, degree=3, extrapolation='constant'), [0]),
                                            ('w', 'passthrough', [1])]), Ridge(alpha=1.0))

def make_design(Xa, Xn, y, tr, te, i_temp, i_wkend):
    """Fill gaps with training medians and add the temperature-curve column. Train uses clean weather, test uses noisy."""
    med = np.nanmedian(Xa[tr], axis=0)
    med = np.where(np.isnan(med), 0, med)
    fill = lambda A: np.where(np.isnan(A), med, A)
    tsp = make_temp_spline().fit(fill(Xa[tr])[:, [i_temp, i_wkend]], y[tr])
    add = lambda A: np.column_stack([fill(A), tsp.predict(fill(A)[:, [i_temp, i_wkend]])])
    return add(Xa[tr]), add(Xn[te])

def recency_weights(tr, half_life):
    """Newer training days count more. The weight halves every `half_life` days. None = equal weights."""
    if half_life is None:
        return None
    return 0.5 ** ((tr[-1] - tr) / half_life)

def predict_trees(Xtr, ytr, Xte, sample_weight):
    return {m: make_tree(m).fit(Xtr, ytr, sample_weight=sample_weight).predict(Xte) for m in TREE_MODELS}

def predict_svr(Xtr, ytr, Xte):
    scaler = StandardScaler().fit(Xtr)
    mu, sd = ytr.mean(), ytr.std() + 1e-6
    model = SVR(C=1.0, epsilon=0.1).fit(scaler.transform(Xtr), (ytr - mu) / sd)
    return model.predict(scaler.transform(Xte)) * sd + mu

def predict_ridge(Xtr, ytr, Xte):
    return make_pipeline(StandardScaler(), Ridge(alpha=30.0)).fit(Xtr, ytr).predict(Xte)

def predict_arima(y, tr, te, fallback):
    """ARIMA(2,0,1) on daily totals. One-step-ahead forecast = day-ahead forecast."""
    try:
        fit = ARIMA(y[:tr[-1] + 1], order=(2, 0, 1), trend='c').fit()
        return fit.apply(y[:te[-1] + 1]).fittedvalues[te]
    except Exception:
        return fallback[te]

def lightgbm_variants(design_cols, groups):
    """LightGBM runs for the recency study: name -> (design column indices, half-life)."""
    pick = lambda names: [design_cols.index(c) for c in names]
    everything = list(range(len(design_cols)))
    b, r, s, w = groups['base'], groups['recent'], groups['spline'], groups['weather']
    variants = {
        'LightGBM (no recent feats)':    (pick(b + s + w + ['temp_curve']), MAIN_HALF_LIFE),
        'LightGBM (no weather)':         (pick(b + r + s), MAIN_HALF_LIFE),
        'LightGBM (no spline)':          (pick(b + r + w + ['temp_curve']), MAIN_HALF_LIFE),
        'LightGBM (no recency weights)': (everything, None)}
    for hl in HL_SWEEP:
        variants[f'LightGBM HL{hl}'] = (everything, hl)
    return variants

def predict_variants(Xtr, ytr, Xte, tr, variants):
    out = {}
    for name, (c, hl) in variants.items():
        model = make_tree('LightGBM').fit(Xtr[:, c], ytr, sample_weight=recency_weights(tr, hl))
        out[name] = model.predict(Xte[:, c])
    return out

# =============================================================================
# 6. STAGE 1: ROLLING-ORIGIN FORECASTS PER HOME (slow, cached)
# =============================================================================
def prepare_home(ds):
    """Daily table, valid days, fit mask and all features for one home. None if too little data."""
    idx, tot = daily_total(ds['e15'], ds['spd'])
    ok = (tot.notna() & (idx >= idx[0] + pd.Timedelta(days=WARMUP))).values
    valid = np.where(ok)[0]
    if len(valid) < 250:
        print(f"[{ds['name']}] only {len(valid)} usable days, skipped"); return None
    init_n = int(len(valid) * INIT_FRAC)
    fit_mask = np.asarray(idx < idx[valid[init_n]])
    ZL, ZS, day_sus = zone_tables(ds['e15'], idx, ds['sph'])
    EV = event_series(ZS, day_sus, tot, fit_mask)
    SPL = spline_spike_series(ds['e15'], idx, ds['spd'])
    peak, count = recent_tables(ds['e15'], idx, tot, fit_mask)
    recent = recent_features(tot, peak, count) if USE_RECENT_FEATS else pd.DataFrame(index=idx)
    D, Dn, groups = build_features(ds, idx, tot, ZL, EV, SPL, load_weather(ds, idx), fit_mask, recent)
    return dict(idx=idx, tot=tot, valid=valid, init_n=init_n, fit_mask=fit_mask, D=D, Dn=Dn, groups=groups)

def design_matrices(P):
    g = P['groups']
    cols = g['base'] + g['recent'] + g['spline'] + g['weather']
    return cols, P['D'][cols].values.astype(np.float32), P['Dn'][cols].values.astype(np.float32)

def reference_forecasts(P):
    """4-week same-weekday mean and naive 7d (falls back to the mean when a lag is missing)."""
    t0 = np.nanmean(P['tot'].values[P['fit_mask']])
    m4 = P['D']['mean_4w_wkday'].values
    mean4w = np.where(np.isnan(m4), t0, m4)
    naive7 = P['tot'].shift(7).values
    return mean4w, np.where(np.isnan(naive7), mean4w, naive7)

def make_blocks(valid, init_n):
    blocks = [valid[i:i + STEP] for i in range(init_n, len(valid), STEP)]
    return [b for b in blocks if len(b) >= 7]

def forecast_fold(ctx, tr, te):
    """All member forecasts for one test block."""
    y = ctx['y']
    Xtr, Xte = make_design(ctx['Xa'], ctx['Xn'], y, tr, te, ctx['i_temp'], ctx['i_wkend'])
    out = dict(predict_trees(Xtr, y[tr], Xte, recency_weights(tr, MAIN_HALF_LIFE)))
    out['SVR'] = predict_svr(Xtr, y[tr], Xte)
    out['Ridge'] = predict_ridge(Xtr, y[tr], Xte)
    out['ARIMA'] = predict_arima(y, tr, te, ctx['naive7'])
    out.update(predict_variants(Xtr, y[tr], Xte, tr, ctx['variants']))
    return out

def rolling_origin(ctx, blocks, valid):
    """Retrain every STEP days on all earlier days."""
    names = TREE_MODELS + BENCHMARKS + list(ctx['variants'])
    PRED = {m: np.full(len(ctx['y']), np.nan) for m in names}
    for te in tqdm(blocks, desc='folds', leave=False):
        tr = valid[valid < te[0]]
        for m, p in forecast_fold(ctx, tr, te).items():
            PRED[m][te] = p
    return {m: np.clip(p, 0, None) for m, p in PRED.items()}

def forecast_home(ds):
    P = prepare_home(ds)
    if P is None:
        return None
    cols, Xa, Xn = design_matrices(P)
    variants = lightgbm_variants(cols + ['temp_curve'], P['groups']) if RUN_ABLATIONS else {}
    mean4w, naive7 = reference_forecasts(P)
    y = P['tot'].values
    ctx = dict(Xa=Xa, Xn=Xn, y=y, i_temp=cols.index('t_mean'), i_wkend=cols.index('is_weekend'),
               naive7=naive7, variants=variants)
    blocks = make_blocks(P['valid'], P['init_n'])
    PRED = rolling_origin(ctx, blocks, P['valid'])
    return dict(name=ds['name'], idx=P['idx'], y=y, blocks=blocks, rows=np.concatenate(blocks),
                preds=PRED, naive=naive7, mean4w=mean4w, scale=float(np.nanstd(y[P['fit_mask']])),
                regime=P['D'][['is_weekend', 'away_yday', 'hdd', 'mean_7d']].reset_index(drop=True),
                dataset=ds['dataset'])

def get_forecasts(ds):
    cache = f"preds_{ds['name']}.pkl"                  # REFIT keeps its old names: preds_House_N.pkl
    if USE_PRED_CACHE and os.path.exists(cache):
        with open(cache, 'rb') as f:
            F = pickle.load(f)
        F.setdefault('dataset', ds['dataset'])
        return F
    F = forecast_home(ds)
    if F is not None:
        with open(cache, 'wb') as f:
            pickle.dump(F, f)
    return F

# =============================================================================
# 7. STAGE 1b: GLOBAL NEURAL MODEL (N-HiTS-lite + Home_ID), one per dataset
# =============================================================================
def lookback_matrix(y, L):
    """Row t holds y[t-L .. t-1] (NaN where unavailable)."""
    n = len(y)
    W = np.full((n, L), np.nan)
    for lag in range(1, L + 1):
        W[lag:, L - lag] = y[:n - lag]
    return W

def panel_entry(ds, F):
    """What the global model needs for one home: load, look-back, covariates (clean + noisy weather)."""
    idx, y = F['idx'], F['y'].astype(np.float64)
    cal = calendar_features(idx, ds)
    wx = weather_features(load_weather(ds, idx))
    return dict(name=F['name'], idx=idx, y=y, blocks=F['blocks'], win=lookback_matrix(y, NN_LOOKBACK),
                cov=pd.concat([cal, wx], axis=1).values.astype(np.float64),
                cov_noisy=pd.concat([cal, add_forecast_noise(wx)], axis=1).values.astype(np.float64))

def add_day_numbers(entries):
    """Common day counter across homes of one dataset, so cutoffs share one calendar."""
    origin = min(e['idx'][0] for e in entries)
    for e in entries:
        e['dn'] = np.asarray((e['idx'] - origin).days)

def cutoff_jobs(entries):
    """cutoff day -> [(home k, test block)]. Each block uses the latest grid cutoff <= its first day."""
    jobs = {}
    for k, e in enumerate(entries):
        for te in e['blocks']:
            c = int(e['dn'][te[0]] // NN_GRID_DAYS) * NN_GRID_DAYS
            jobs.setdefault(c, []).append((k, te))
    return jobs

def train_rows(e, c):
    """Days strictly before the cutoff, with a known load and a full look-back."""
    ok = (e['dn'] < c) & np.isfinite(e['y']) & (np.arange(len(e['y'])) >= NN_LOOKBACK)
    return np.where(ok)[0]

def home_scale(e, c):
    """Each home is scaled by its own mean load before the cutoff."""
    m = (e['dn'] < c) & np.isfinite(e['y'])
    s = e['y'][m].mean() if m.any() else 1.0
    return s if s > 1e-6 else 1.0

def cov_stats(entries, c):
    """Mean and std of the covariates, from training days only."""
    stack = np.vstack([e['cov'][train_rows(e, c)] for e in entries])
    mu, sd = np.nanmean(stack, axis=0), np.nanstd(stack, axis=0)
    return np.where(np.isnan(mu), 0, mu), np.where(np.isnan(sd) | (sd < 1e-6), 1.0, sd)

def make_inputs(e, rows, scale, stats, noisy):
    """Scaled look-back window and side inputs (covariates + share of missing look-back days)."""
    mu, sd = stats
    win = e['win'][rows] / scale
    miss = np.isnan(win)
    win = np.where(miss, 1.0, win)
    cov = np.clip(np.nan_to_num((e['cov_noisy' if noisy else 'cov'][rows] - mu) / sd), -5, 5)
    side = np.hstack([cov, miss.mean(axis=1, keepdims=True)])
    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
    return to_t(win), to_t(side)

def training_tensors(entries, c, stats):
    W, S, H, T = [], [], [], []
    for k, e in enumerate(entries):
        rows = train_rows(e, c)
        if len(rows) == 0:
            continue
        sc = home_scale(e, c)
        w, s = make_inputs(e, rows, sc, stats, noisy=False)
        W.append(w); S.append(s)
        H.append(torch.full((len(rows),), k, dtype=torch.long, device=DEVICE))
        T.append(torch.tensor(e['y'][rows] / sc, dtype=torch.float32, device=DEVICE))
    return torch.cat(W), torch.cat(S), torch.cat(H), torch.cat(T)

class NHiTSBlock(nn.Module):
    """Pool the residual look-back at one rate, then predict a backcast and a forecast."""
    def __init__(self, n_in, pool, n_side):
        super().__init__()
        self.pool = nn.AvgPool1d(pool, stride=pool, ceil_mode=True)
        n_pooled = -(-n_in // pool)
        self.mlp = nn.Sequential(nn.Linear(n_pooled + n_side, NN_HIDDEN), nn.ReLU(), nn.Dropout(NN_DROPOUT),
                                 nn.Linear(NN_HIDDEN, NN_HIDDEN), nn.ReLU())
        self.back, self.fore = nn.Linear(NN_HIDDEN, n_in), nn.Linear(NN_HIDDEN, 1)

    def forward(self, res, side):
        z = self.pool(res.unsqueeze(1)).squeeze(1)
        h = self.mlp(torch.cat([z, side], dim=1))
        return self.back(h), self.fore(h).squeeze(1)

class NHiTSLite(nn.Module):
    """Stack of blocks with residual backcasts. Home_ID enters as a learned embedding."""
    def __init__(self, n_home, n_in, n_cov):
        super().__init__()
        self.emb = nn.Embedding(n_home, NN_EMB)
        self.blocks = nn.ModuleList(NHiTSBlock(n_in, p, n_cov + NN_EMB) for p in NN_POOLS)
        self.bias = nn.Parameter(torch.ones(1))                 # scaled load has mean 1

    def forward(self, win, cov, hid):
        side = torch.cat([cov, self.emb(hid)], dim=1)
        res, out = win, self.bias.expand(win.shape[0])
        for block in self.blocks:
            back, fore = block(res, side)
            res, out = res - back, out + fore
        return out

def train_epoch(net, opt, data):
    W, S, H, T = data
    net.train()
    perm = torch.randperm(len(T), device=DEVICE)
    total = 0.0
    for i in range(0, len(T), NN_BATCH):
        b = perm[i:i + NN_BATCH]
        loss = TF.mse_loss(net(W[b], S[b], H[b]), T[b])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        total += loss.item() * len(b)
    return total / len(T)

def fit_nn(data, n_home, seed):
    torch.manual_seed(seed)
    W, S = data[0], data[1]
    net = NHiTSLite(n_home, W.shape[1], S.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=NN_LR, weight_decay=NN_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=NN_EPOCHS)
    losses = []
    for _ in range(NN_EPOCHS):
        losses.append(train_epoch(net, opt, data)); sched.step()
    NN_LOSS.append(np.array(losses))
    return net.eval()

@torch.no_grad()
def predict_nets(nets, w, s, h):
    return np.mean([net(w, s, h).cpu().numpy() for net in nets], axis=0)

def run_cutoff(entries, c, items, preds):
    """Train on every home's days before cutoff c, then forecast the blocks assigned to c."""
    if sum(len(train_rows(e, c)) for e in entries) < NN_MIN_SAMPLES:
        return
    stats = cov_stats(entries, c)
    data = training_tensors(entries, c, stats)
    nets = [fit_nn(data, len(entries), seed) for seed in range(NN_SEEDS)]
    for k, te in items:
        e, sc = entries[k], home_scale(entries[k], c)
        w, s = make_inputs(e, te, sc, stats, noisy=True)             # test days: noisy weather
        h = torch.full((len(te),), k, dtype=torch.long, device=DEVICE)
        preds[e['name']][te] = predict_nets(nets, w, s, h) * sc

def global_nn_forecasts(entries, tag):
    """name -> array of NHiTS day-ahead forecasts (NaN outside test blocks). Cached per dataset."""
    cache = f'preds_nn_{tag}.pkl'
    if USE_PRED_CACHE and os.path.exists(cache):
        with open(cache, 'rb') as f:
            return pickle.load(f)
    add_day_numbers(entries)
    jobs = cutoff_jobs(entries)
    preds = {e['name']: np.full(len(e['y']), np.nan) for e in entries}
    for i, (c, items) in enumerate(sorted(jobs.items())):
        run_cutoff(entries, c, items, preds)
        print(f"    [{tag}] NN cutoff {i + 1}/{len(jobs)} done", flush=True)
    with open(cache, 'wb') as f:
        pickle.dump(preds, f)
    return preds

def attach_nn(group, tag):
    """Put the NHiTS forecast into each home's preds (gaps fall back to the 4-week mean)."""
    entries = [e for _, e in group]
    nn_preds = global_nn_forecasts(entries, tag)
    for F, e in group:
        p = nn_preds[F['name']]
        F['preds']['NHiTS'] = np.clip(np.where(np.isnan(p), F['mean4w'], p), 0, None)

# =============================================================================
# 8. STAGE 2: ENSEMBLES (weights only from earlier folds, never from the fold being tested)
# =============================================================================
def equal_weights(M):
    return np.ones(M) / M

def to_simplex(w):
    """Clip negatives, normalise to sum 1 (equal weights if nothing is left)."""
    w = np.clip(w, 0, None)
    return w / w.sum() if w.sum() > 1e-9 else equal_weights(len(w))

def nnls_weights(Ph, yh, bh, Rh):
    w, _ = nnls(Ph, yh)
    return to_simplex(w)

def coalition_skill(Ph, yh, bh, members):
    """Skill vs the 4-week mean: 1 - MSE(coalition mean) / MSE(4-week mean). Empty coalition = 0."""
    if not members:
        return 0.0
    pred = Ph[:, sorted(members)].mean(axis=1)
    return 1 - np.mean((yh - pred) ** 2) / np.mean((yh - bh) ** 2)

def game_weights(Ph, yh, bh, rule):
    """Shapley value (size-weighted) or Banzhaf index (all coalitions equal) as ensemble weights."""
    M = Ph.shape[1]
    value = {frozenset(S): coalition_skill(Ph, yh, bh, S)
             for r in range(M + 1) for S in itertools.combinations(range(M), r)}
    credit = np.zeros(M)
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for r in range(M):
            coef = factorial(r) * factorial(M - r - 1) / factorial(M) if rule == 'shapley' else 1 / 2 ** (M - 1)
            for S in itertools.combinations(others, r):
                S = frozenset(S)
                credit[i] += coef * (value[S | {i}] - value[S])
    return to_simplex(credit)

def shapley_weights(Ph, yh, bh, Rh):
    return game_weights(Ph, yh, bh, 'shapley')

def banzhaf_weights(Ph, yh, bh, Rh):
    return game_weights(Ph, yh, bh, 'banzhaf')

def regime_masks(R):
    wk, hdd, lvl, away = R['is_weekend'].values, R['hdd'].values, R['mean_7d'].values, R['away_yday'].values
    hdd_med, lvl_med = np.nanmedian(hdd), np.nanmedian(lvl)
    masks = {'weekday': wk == 0, 'weekend': wk == 1, 'cold': hdd >= hdd_med, 'mild': hdd < hdd_med,
             'high level': lvl >= lvl_med, 'low level': lvl < lvl_med, 'away yesterday': away == 1}
    return {k: m for k, m in masks.items() if m.sum() >= 15}

def nash_weights(Ph, yh, bh, Rh):
    """Maximise the product of every regime's gain over the 4-week mean (sum of logs)."""
    M, masks = Ph.shape[1], regime_masks(Rh)
    base_mse = {r: np.mean((yh[m] - bh[m]) ** 2) + 1e-9 for r, m in masks.items()}

    def neg_log_nash(w):
        ens, total = Ph @ w, 0.0
        for r, m in masks.items():
            gain = 1 - np.mean((yh[m] - ens[m]) ** 2) / base_mse[r]
            total += np.log(max(gain, 1e-3))
        return -total

    best_w, best_f = equal_weights(M), neg_log_nash(equal_weights(M))
    for w0 in (equal_weights(M), nnls_weights(Ph, yh, bh, Rh)):
        r = minimize(neg_log_nash, w0, method='SLSQP', bounds=[(0, 1)] * M,
                     constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}])
        if r.fun < best_f:
            best_w, best_f = to_simplex(r.x), r.fun
    return best_w

WEIGHT_RULES = {'ENS NNLS': nnls_weights, 'ENS Shapley': shapley_weights,
                'ENS Banzhaf': banzhaf_weights, 'ENS Nash': nash_weights}

def rolling_weighted_ensemble(rule, P, y, base, R, blocks):
    """For each test fold, fit the weights on all earlier folds (their forecasts and actuals)."""
    pred, used = np.full(len(y), np.nan), []
    for fi, te in enumerate(blocks):
        if fi < MIN_HISTORY_FOLDS:
            w = equal_weights(P.shape[1])
        else:
            h = np.concatenate(blocks[:fi])
            w = rule(P[h], y[h], base[h], R.iloc[h])
        pred[te] = P[te] @ w
        used.append(w)
    return pred, np.mean(used, axis=0)

def hedge_ensemble(P, y, rows, scale):
    """Returns forecast, average weights, and the full weight path (rows x players)."""
    M = P.shape[1]
    cum, pred, path = np.zeros(M), np.full(len(y), np.nan), np.full((len(y), M), np.nan)
    for t in rows:                                              # rows are in time order
        w = np.exp(-HEDGE_ETA * (cum - cum.min()))
        w /= w.sum()
        pred[t], path[t] = P[t] @ w, w
        loss = np.minimum(np.abs(y[t] - P[t]) / scale, 3.0)     # yesterday's actual is known by tomorrow
        cum = HEDGE_DECAY * cum + loss
    return pred, np.nanmean(path[rows], axis=0), path

def players_matrix(F):
    """Columns: mean of the 4 trees, ARIMA, then every neural/foundation player."""
    P = F['preds']
    return np.column_stack([np.mean([P[m] for m in TREE_MODELS], axis=0), P['ARIMA']] + [P[m] for m in NEURAL])

def five_members(F):
    return np.column_stack([F['preds'][m] for m in TREE_MODELS + ['ARIMA']])

def simple_ensembles(F, Q):
    trees, arima = Q[:, 0], Q[:, 1]
    return {'ENS mean (trees)': trees,
            'ENS mean (trees+ARIMA)': five_members(F).mean(axis=1),      # 4 trees + ARIMA, equal weights
            'ENS hybrid 50/50': 0.5 * trees + 0.5 * arima,
            'ENS mean (3 players)': Q.mean(axis=1)}                      # = all players, equal weights

def ablation_ensembles(Q):
    return {f'ABL without {m}': np.delete(Q, k, axis=1).mean(axis=1) for k, m in enumerate(PLAYERS)}

def build_ensembles(F):
    """Returns predictions, average weights per method, and the Hedge weight path."""
    Q, y = players_matrix(F), F['y']
    ens = simple_ensembles(F, Q)
    ens.update(ablation_ensembles(Q))
    weights, paths = {}, {}
    for name, rule in WEIGHT_RULES.items():
        ens[name], weights[name] = rolling_weighted_ensemble(rule, Q, y, F['mean4w'], F['regime'], F['blocks'])
    ens['ENS Hedge'], weights['ENS Hedge'], paths['ENS Hedge'] = hedge_ensemble(Q, y, F['rows'], F['scale'])
    ens['ENS Hedge (old 5)'] = hedge_ensemble(five_members(F), y, F['rows'], F['scale'])[0]
    return ens, weights, paths

# =============================================================================
# 9. SCORING AND ACROSS-HOMES STATISTICS
# =============================================================================
def score_home(F, ens):
    rows = F['rows']
    y = F['y'][rows]
    preds = {'Naive 7d': F['naive'], 'Mean 4 wk': F['mean4w'], **F['preds'], **ens}
    out = []
    for name, p in preds.items():
        p = np.clip(p[rows], 0, None)
        e = p - y
        out.append(dict(home=F['name'], dataset=F['dataset'], model=name,
                        R2=r2_score(y, p),
                        RMSE=np.sqrt(np.mean(e ** 2)),
                        MAE=np.mean(np.abs(e)),
                        nRMSE=100 * np.sqrt(np.mean(e ** 2)) / y.mean(),
                        zMAE=np.mean(np.abs(e)) / y.std(),
                        MAPE=100 * np.mean(np.abs(e) / np.maximum(y, 0.1 * y.mean())),
                        sMAPE=100 * np.mean(2 * np.abs(e) / (np.abs(y) + np.abs(p) + 1e-9)),
                        Bias=e.mean()))
    return out

def compare(RM, model, ref):
    """Median RMSE gain (%) of model over ref, and a one-sided Wilcoxon p-value across homes."""
    if model == ref:
        return np.nan, np.nan
    gain = 100 * (1 - RM[model] / RM[ref])
    try:
        p = wilcoxon(RM[ref], RM[model], alternative='greater')[1]
    except Exception:
        p = np.nan
    return gain.median(), p

LEADER_REFS = ('ARIMA', 'SVR', 'ENS mean (trees)', 'ENS hybrid 50/50')

def leaderboard(R2, RM, models):
    rows = []
    for m in models:
        row = {'model': m, 'median R2': R2[m].median(), 'mean R2': R2[m].mean(), 'median RMSE': RM[m].median()}
        for ref in LEADER_REFS:
            row[f'gain vs {ref} %'], row[f'p vs {ref}'] = compare(RM, m, ref)
        row['homes beating ARIMA'] = int((RM[m] < RM['ARIMA']).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index('model')

def recency_study(R2, RM):
    """LightGBM with and without each idea. 'change' is measured against the main LightGBM."""
    names = [c for c in R2.columns if c.startswith('LightGBM')]
    main = 'LightGBM'
    print(f"main LightGBM: recent features = {USE_RECENT_FEATS}, half-life = {MAIN_HALF_LIFE} days")
    print(f"{'variant':<32s} {'median R2':>9s} {'change':>9s} {'homes better':>13s} {'RMSE gain %':>12s} {'p':>7s}")
    for m in [main] + [n for n in names if n != main]:
        d = R2[m] - R2[main]
        g, p = compare(RM, main, m)
        if m == main:
            print(f"{m:<32s} {R2[m].median():9.3f}")
        else:
            print(f"{m:<32s} {R2[m].median():9.3f} {d.median():+9.4f} {int((d > 0).sum()):>13d} "
                  f"{(-g if g == g else np.nan):12.2f} {p:7.3f}")
    print("(change = variant minus main LightGBM; RMSE gain % = how much better the variant is than main)")

KEY_MODELS = ['Naive 7d', 'Mean 4 wk', 'ARIMA', 'SVR', 'Ridge', 'LightGBM', 'CatBoost', 'ExtraTrees',
              'RandomForest', 'NHiTS', 'ENS mean (trees)', 'ENS mean (trees+ARIMA)', 'ENS hybrid 50/50',
              'ENS mean (3 players)', 'ENS Hedge']

def error_table(scores):
    """Median over homes of every error metric. MAE/naive below 1 means better than naive 7d."""
    cols = ['R2', 'RMSE', 'MAE', 'nRMSE', 'MAPE', 'sMAPE', 'zMAE', 'Bias']
    T = scores[scores['model'].isin(KEY_MODELS)].groupby('model')[cols].median().reindex(KEY_MODELS)
    mae = scores.pivot(index='home', columns='model', values='MAE')
    T['MAE/naive'] = [(mae[m] / mae['Naive 7d']).median() for m in T.index]
    return T

FMT = lambda v: f'{v:.3f}'

def print_leaderboard(R2, RM, models):
    print("\n===== 1. LEADERBOARD (median over homes; gains are RMSE, p = one-sided Wilcoxon) =====")
    print(leaderboard(R2, RM, models).sort_values('median R2', ascending=False).to_string(float_format=FMT))

def print_ablation(R2):
    print("\n===== 2. ABLATION: drop one player from the equal-weight ensemble of all players =====")
    full = 'ENS mean (3 players)'
    print(f"full ensemble ({', '.join(PLAYERS)}): median R2 {R2[full].median():.3f}")
    for m in PLAYERS:
        a = f'ABL without {m}'
        d = R2[a] - R2[full]
        print(f"  {a:<26s} median R2 {R2[a].median():.3f} | change vs full {d.median():+.4f} | homes that got worse {int((d < 0).sum())}")

def print_weights(weights_rows):
    print("\n===== 4. AVERAGE ENSEMBLE WEIGHTS (median over homes) =====")
    W = pd.DataFrame(weights_rows)
    print(W.groupby('method')[PLAYERS].median().to_string(float_format=FMT))
    return W

def print_errors(scores):
    print("\n===== 5. ERROR TABLE (median over homes) =====")
    print("RMSE, MAE, Bias in kWh/day | nRMSE, MAPE, sMAPE in % | zMAE = MAE / std of load | MAE/naive < 1 beats naive 7d")
    print(error_table(scores).to_string(float_format=FMT))

def report(scores, weights_rows):
    R2 = scores.pivot(index='home', columns='model', values='R2')
    RM = scores.pivot(index='home', columns='model', values='RMSE')
    ensembles = (['ENS mean (trees)', 'ENS mean (trees+ARIMA)', 'ENS hybrid 50/50', 'ENS mean (3 players)']
                 + list(WEIGHT_RULES) + ['ENS Hedge', 'ENS Hedge (old 5)'])
    singles = ['Naive 7d', 'Mean 4 wk'] + BENCHMARKS + TREE_MODELS + NEURAL
    print_leaderboard(R2, RM, singles + ensembles)
    print_ablation(R2)
    if RUN_ABLATIONS:
        print("\n===== 3. RECENCY STUDY (LightGBM variants) =====")
        recency_study(R2, RM)
    W = print_weights(weights_rows)
    print_errors(scores)
    return R2, RM, ensembles, singles, W

# =============================================================================
# 10. PLOTS
# =============================================================================
def short(name):
    return name.replace('ENS ', '').replace('House_', 'H')

def plot_r2_boxes(ax, R2, order):
    ax.boxplot([R2[m].values for m in order], showmeans=True)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([short(m) for m in order], rotation=60, ha='right')
    ax.axhline(0, color='k', lw=0.6); ax.set_ylim(-1, 1); ax.set_ylabel('Daily R2 per home')
    ax.grid(axis='y', alpha=0.3); ax.set_title('R2 across homes (box = quartiles, triangle = mean)')

def plot_weight_heatmap(fig, ax, W, method):
    hw = W[W['method'] == method].set_index('home')[PLAYERS]
    im = ax.imshow(hw.values, aspect='auto', cmap='Reds', vmin=0, vmax=1)
    ax.set_xticks(range(len(PLAYERS))); ax.set_xticklabels(PLAYERS, rotation=30, ha='right')
    ax.set_yticks(range(len(hw))); ax.set_yticklabels([short(h) for h in hw.index], fontsize=7)
    ax.set_title(f'Average {method.replace("ENS ", "")} weight per home'); fig.colorbar(im, ax=ax)

def plot_summary(R2, singles, ensembles, W):
    fig, ax = plt.subplots(1, 2, figsize=(18, 5.5), gridspec_kw={'width_ratios': [2.4, 1]})
    plot_r2_boxes(ax[0], R2, singles + ensembles)
    plot_weight_heatmap(fig, ax[1], W, 'ENS Hedge')
    plt.tight_layout(); plt.savefig('ensemble_summary.png', dpi=150, bbox_inches='tight'); plt.show()

def plot_home_gains(RM):
    g1 = 100 * (1 - RM['ENS Hedge'] / RM['ARIMA'])
    g2 = 100 * (1 - RM['ENS Hedge'] / RM['ENS hybrid 50/50'])
    order = g1.sort_values().index
    x, w = np.arange(len(order)), 0.4
    fig, ax = plt.subplots(figsize=(16, 4.5))
    ax.bar(x - w / 2, g1[order], w, label='Hedge vs ARIMA', color='#FF6B35')
    ax.bar(x + w / 2, g2[order], w, label='Hedge vs hybrid 50/50', color='steelblue')
    ax.axhline(0, color='k', lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels([short(h) for h in order], rotation=60, ha='right')
    ax.set_ylabel('RMSE gain (%)'); ax.set_title('Per-home RMSE gain of the Hedge ensemble (positive = better)')
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout(); plt.savefig('hedge_gain_per_home.png', dpi=150, bbox_inches='tight'); plt.show()

def plot_nn_vs_trees(scores, R2):
    ds_of = scores.drop_duplicates('home').set_index('home')['dataset']
    vals = R2[['ENS mean (trees)', 'NHiTS']].values
    lo, hi = np.nanmin(vals) - 0.05, np.nanmax(vals) + 0.05
    fig, ax = plt.subplots(figsize=(6, 6))
    for tag in ds_of.unique():
        h = ds_of[ds_of == tag].index
        ax.scatter(R2.loc[h, 'ENS mean (trees)'], R2.loc[h, 'NHiTS'], s=45, label=tag, alpha=0.85)
    ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8)
    wins = int((R2['NHiTS'] > R2['ENS mean (trees)']).sum())
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel('R2 mean of trees'); ax.set_ylabel('R2 global NHiTS')
    ax.set_title(f'NHiTS beats the tree mean in {wins} of {len(R2)} homes')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig('nn_vs_trees.png', dpi=150, bbox_inches='tight'); plt.show()

def plot_nn_loss():
    if not NN_LOSS:
        return                                                   # forecasts came from the cache
    Ls = np.array(NN_LOSS)
    ep = np.arange(1, Ls.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(ep, np.percentile(Ls, 10, axis=0), np.percentile(Ls, 90, axis=0), alpha=0.25, color='crimson')
    ax.plot(ep, np.median(Ls, axis=0), color='crimson', lw=2)
    ax.set_yscale('log'); ax.set_xlabel('Epoch'); ax.set_ylabel('Training MSE (scaled load)')
    ax.set_title(f'NHiTS training loss (median and 10-90% band over {len(Ls)} fits)'); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig('nn_loss.png', dpi=150, bbox_inches='tight'); plt.show()

def plot_detail(F, ens, best):
    sel = F['rows'][-90:]; x = F['idx'][sel]
    lines = [('Actual', 'k', 1.3, '-', F['y']),
             ('Same day last week', 'steelblue', 1, '--', F['naive']),
             ('ARIMA', 'green', 1, '-', F['preds']['ARIMA']),
             ('NHiTS (global)', 'crimson', 1, '-', F['preds']['NHiTS']),
             ('Mean of trees', 'purple', 1, '-', ens['ENS mean (trees)']),
             (best, '#FF6B35', 1.8, '-', ens[best])]
    fig, ax = plt.subplots(figsize=(15, 4.5))
    for label, color, lw, ls, series in lines:
        ax.plot(x, series[sel], color=color, lw=lw, ls=ls, label=label)
    ax.set_ylabel('kWh per day'); ax.legend(ncol=6, fontsize=8); ax.grid(alpha=0.3)
    ax.set_title(f"{F['name']}: last 90 test days"); plt.tight_layout(); plt.show()

def plot_hedge_path(F, path):
    rows = F['rows']
    fig, ax = plt.subplots(figsize=(15, 3.5))
    ax.stackplot(F['idx'][rows].to_numpy(), path[rows].T, labels=PLAYERS, alpha=0.85)
    ax.set_ylim(0, 1); ax.set_ylabel('Hedge weight'); ax.legend(loc='upper left', ncol=len(PLAYERS), fontsize=8)
    ax.set_title(f"{F['name']}: how Hedge shifts weight between players over the test period")
    plt.tight_layout(); plt.show()

def make_plots(scores, R2, RM, ensembles, singles, W, detail):
    plot_summary(R2, singles, ensembles, W)
    plot_home_gains(RM)
    plot_nn_vs_trees(scores, R2)
    plot_nn_loss()
    best = R2[ensembles].median().idxmax()
    print(f"\nBest ensemble by median R2 (pooled): {best}")
    for name, (F, ens, paths) in detail.items():
        plot_detail(F, ens, best)
        plot_hedge_path(F, paths['ENS Hedge'])

# =============================================================================
# 11. MAIN
# =============================================================================
def collect_homes():
    """Stage 1 for every home, grouped by dataset: [(forecast dict, panel entry), ...]."""
    groups = {}
    for ds in iter_homes():
        t0 = time.time()
        print(f"[{ds['name']}] stage 1 start", flush=True)
        try:
            F = get_forecasts(ds)
            if F is not None:
                groups.setdefault(ds['dataset'], []).append((F, panel_entry(ds, F)))
            print(f"[{ds['name']}] stage 1 done in {time.time() - t0:.0f}s", flush=True)
        except Exception as ex:
            print(f"[{ds['name']}] failed: {ex}")
    return groups

def weight_rows(name, weights):
    return [dict(home=name, method=m, **dict(zip(PLAYERS, w))) for m, w in weights.items()]

def print_home_line(F, sc):
    r2 = {s['model']: s['R2'] for s in sc}
    print(f"{F['name']:<20s} {len(F['rows']):>4d} days | R2 naive {r2['Naive 7d']:.2f}  ARIMA {r2['ARIMA']:.2f}  "
          f"trees {r2['ENS mean (trees)']:.2f}  NHiTS {r2['NHiTS']:.2f}  hybrid {r2['ENS hybrid 50/50']:.2f}  "
          f"Hedge {r2['ENS Hedge']:.2f}")

def evaluate_all(groups):
    all_scores, w_rows, detail = [], [], {}
    for group in groups.values():
        for F, _ in group:
            try:
                ens, weights, paths = build_ensembles(F)
                sc = score_home(F, ens)
            except Exception as ex:
                print(f"[{F['name']}] failed: {ex}"); continue
            all_scores += sc
            w_rows += weight_rows(F['name'], weights)
            if F['name'] in DETAIL_HOMES:
                detail[F['name']] = (F, ens, paths)
            print_home_line(F, sc)
    return pd.DataFrame(all_scores), w_rows, detail

def main():
    print(f"Datasets: {RUN_DATASETS} | players: {PLAYERS} | device: {DEVICE}")
    groups = collect_homes()
    for tag, group in groups.items():
        print(f"\n--- global NHiTS for {tag} ({len(group)} homes) ---")
        attach_nn(group, tag)
    print()
    scores, w_rows, detail = evaluate_all(groups)
    scores.to_csv('ensemble_scores.csv', index=False)
    for tag in scores['dataset'].unique():
        sub = scores[scores['dataset'] == tag]
        print(f"\n################ DATASET: {tag} ({sub['home'].nunique()} homes) ################")
        report(sub, [w for w in w_rows if w['home'] in set(sub['home'])])
    print("\n################ ALL HOMES POOLED ################")
    R2, RM, ensembles, singles, W = report(scores, w_rows)
    make_plots(scores, R2, RM, ensembles, singles, W, detail)

if __name__ == "__main__":
    main()