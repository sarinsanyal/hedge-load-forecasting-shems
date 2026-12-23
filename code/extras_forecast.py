"""
Extras: LSTM baseline, Chronos-Bolt (zero-shot), CER dataset, day-ahead range + pinball loss, final run.
Delete preds_lstm_*.pkl / preds_chronos_*.pkl if you change settings.
Restart the kernel after re-writing this file (it patches load_study at import).
"""
import os, glob, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch, torch.nn as nn
from dateutil.easter import easter
from scipy.stats import wilcoxon
import load_study as L
warnings.filterwarnings('ignore')

LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT, LSTM_LR = 32, 2, 0.2, 1e-3
LSTM_SEEDS, LSTM_EPOCHS, LSTM_PATIENCE, LSTM_VAL_FRAC = 3, 40, 5, 0.1
LSTM_SINGLE = False                    # True = also train one LSTM per home (no pooling), as in Shi et al.
CHRONOS_MODEL, CHRONOS_CONTEXT = 'amazon/chronos-bolt-small', 256
CER_DIR = '/kaggle/input/datasets/sarinsanyal/cer-electricity-irish'
CER_HOMES = 40                         # random 1-E-E residential meters; use 20 for a quick first run
SHI_REF = 'Shi et al. 2018 (pooled deep RNN): vs ARIMA 19.5%, vs SVR 13.1%, vs LSTM 6.5%'

# ---------------------------------------------------------------- 1. pooled LSTM (baseline)
class LSTMNet(nn.Module):
    def __init__(self, n_home, n_side):
        super().__init__()
        self.emb = nn.Embedding(n_home, L.NN_EMB)
        self.rnn = nn.LSTM(1, LSTM_HIDDEN, LSTM_LAYERS, batch_first=True,
                           dropout=LSTM_DROPOUT if LSTM_LAYERS > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(LSTM_HIDDEN + n_side + L.NN_EMB, 64), nn.ReLU(),
                                  nn.Dropout(LSTM_DROPOUT), nn.Linear(64, 1))
        self.bias = nn.Parameter(torch.ones(1))

    def forward(self, win, side, hid):
        out, _ = self.rnn(win.unsqueeze(-1))
        z = torch.cat([out[:, -1], side, self.emb(hid)], dim=1)
        return self.bias + self.head(z).squeeze(1)

def val_mask(entries, c, n_total):
    """Last LSTM_VAL_FRAC rows of every home (chronological) are validation rows."""
    val, start = torch.zeros(n_total, dtype=torch.bool, device=L.DEVICE), 0
    for e in entries:
        n = len(L.train_rows(e, c))
        if n:
            val[start + n - max(int(n * LSTM_VAL_FRAC), 1): start + n] = True
            start += n
    return val

@torch.no_grad()
def val_loss(net, data):
    net.eval(); W, S, H, T = data
    return float(((net(W, S, H) - T) ** 2).mean())

def fit_lstm(train, val, n_home, seed):
    torch.manual_seed(seed)
    net = LSTMNet(n_home, train[1].shape[1]).to(L.DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=LSTM_LR, weight_decay=L.NN_WD)
    best, state, bad = np.inf, None, 0
    for _ in range(LSTM_EPOCHS):
        L.train_epoch(net, opt, train)
        v = val_loss(net, val)
        if state is None or v < best - 1e-5:
            best, bad, state = v, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= LSTM_PATIENCE:
                break
    net.load_state_dict(state)
    return net.eval()

def run_lstm_cutoff(entries, c, items, preds):
    if sum(len(L.train_rows(e, c)) for e in entries) < L.NN_MIN_SAMPLES:
        return
    stats = L.cov_stats(entries, c)
    data = L.training_tensors(entries, c, stats)
    vm = val_mask(entries, c, len(data[3]))
    tr, va = tuple(x[~vm] for x in data), tuple(x[vm] for x in data)
    nets = [fit_lstm(tr, va, len(entries), s) for s in range(LSTM_SEEDS)]
    for k, te in items:
        e, sc = entries[k], L.home_scale(entries[k], c)
        w, s = L.make_inputs(e, te, sc, stats, noisy=True)
        h = torch.full((len(te),), k, dtype=torch.long, device=L.DEVICE)
        preds[e['name']][te] = L.predict_nets(nets, w, s, h) * sc

def lstm_forecasts(entries, tag):
    cache = f'preds_lstm_{tag}.pkl'
    if L.USE_PRED_CACHE and os.path.exists(cache):
        return pd.read_pickle(cache)
    L.add_day_numbers(entries)
    jobs = L.cutoff_jobs(entries)
    preds = {e['name']: np.full(len(e['y']), np.nan) for e in entries}
    for i, (c, items) in enumerate(sorted(jobs.items())):
        run_lstm_cutoff(entries, c, items, preds)
        print(f"    [{tag}] LSTM cutoff {i + 1}/{len(jobs)} done", flush=True)
    pd.to_pickle(preds, cache)
    return preds

def fill_gaps(F, p):
    return np.clip(np.where(np.isnan(p), F['mean4w'], p), 0, None)

def attach_lstm(group, tag):
    entries = [e for _, e in group]
    pooled = lstm_forecasts(entries, tag)
    for F, e in group:
        F['preds']['LSTM'] = fill_gaps(F, pooled[F['name']])
        if LSTM_SINGLE:
            single = lstm_forecasts([e], f"{tag}_{F['name']}")
            F['preds']['LSTM single'] = fill_gaps(F, single[F['name']])

# ---------------------------------------------------------------- 2. Chronos-Bolt
def load_chronos():
    try:
        from chronos import BaseChronosPipeline
        return BaseChronosPipeline.from_pretrained(CHRONOS_MODEL, device_map=str(L.DEVICE), torch_dtype=torch.float32)
    except Exception as ex:
        print(f"Chronos unavailable ({ex}). Skipping it.")
        return None

def chronos_home(pipe, F):
    """Day t is forecast from y[:t] only (causal fill), one step ahead, batched."""
    y = pd.Series(F['y']).ffill().bfill().to_numpy()
    rows, out = F['rows'], np.full((3, len(y)), np.nan)
    for i in range(0, len(rows), 64):
        chunk = rows[i:i + 64]
        ctx = [torch.tensor(y[max(0, t - CHRONOS_CONTEXT):t], dtype=torch.float32) for t in chunk]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9])
        out[:, chunk] = q[:, 0, :].cpu().numpy().T
    return dict(lo=out[0], med=out[1], hi=out[2])

def chronos_works(pipe, F):
    try:
        chronos_home(pipe, F)
        return True
    except Exception as ex:
        print(f"Chronos failed on a test call ({ex}). Skipping it.")
        return False

def attach_chronos(pipe, group):
    for F, _ in group:
        cache = f"preds_chronos_{F['name']}.pkl"
        if L.USE_PRED_CACHE and os.path.exists(cache):
            q = pd.read_pickle(cache)
        else:
            q = chronos_home(pipe, F); pd.to_pickle(q, cache)
        F['preds']['Chronos'] = fill_gaps(F, q['med'])
        F['chronos_q'] = q

# ---------------------------------------------------------------- 3. CER (Ireland, half-hourly)
def holidays_ie(years):
    out = set()
    for y in years:
        ea = pd.Timestamp(easter(int(y)))
        out.update([pd.Timestamp(y, 1, 1), pd.Timestamp(y, 3, 17), pd.Timestamp(y, 12, 25), pd.Timestamp(y, 12, 26),
                    ea + pd.Timedelta(days=1), L.first_monday(y, 5), L.first_monday(y, 6),
                    L.first_monday(y, 8), L.last_monday(y, 10)])
    return pd.DatetimeIndex(sorted(out))

_holidays_orig = L.holidays_for
L.holidays_for = lambda cc, years: holidays_ie(years) if cc == 'IE' else _holidays_orig(cc, years)

def cer_files():
    """Real data files only (the upload has folders named File1.txt that contain File1.txt)."""
    fs = glob.glob(os.path.join(CER_DIR, '**', 'File*.txt'), recursive=True)
    return sorted(f for f in fs if os.path.isfile(f))

def cer_alloc_path():
    fs = glob.glob(os.path.join(CER_DIR, '**', '*llocations*.csv'), recursive=True)
    return fs[0] if fs else None

def cer_allowed_ids():
    """1-E-E residential meters (flat tariff, no stimulus = control group)."""
    path = cer_alloc_path()
    if path is None:
        return None
    a = pd.read_csv(path)
    col = {c.lower().strip(): c for c in a.columns}
    m = a[col['code']] == 1
    for key in ('tariff', 'stimulus'):
        c = [x for x in a.columns if key in x.lower()]
        if c:
            m &= a[c[0]].astype(str).str.strip() == 'E'
    return sorted(a.loc[m, col['id']].astype(int))

def cer_pick_ids(files):
    rng, allowed = np.random.default_rng(0), cer_allowed_ids()
    if allowed is None:
        first = pd.read_csv(files[0], sep=' ', header=None, names=['id', 'code', 'kwh'], nrows=5_000_000)
        allowed = sorted(first['id'].unique())
    return set(rng.choice(allowed, size=min(CER_HOMES, len(allowed)), replace=False).tolist())

def cer_read(files, ids):
    parts, dt = [], {'id': 'int32', 'code': 'int32', 'kwh': 'float32'}
    for f in files:
        print(f"    reading {os.path.basename(f)}...", flush=True)
        for ch in pd.read_csv(f, sep=' ', header=None, names=['id', 'code', 'kwh'], dtype=dt, chunksize=5_000_000):
            parts.append(ch[ch['id'].isin(ids)])
    return pd.concat(parts, ignore_index=True)

def cer_series(d):
    """Day code: day*100 + half-hour slot (1-48); day 1 = 2009-01-01."""
    slot = d['code'] % 100
    d = d[(slot >= 1) & (slot <= 48)]
    ts = (pd.Timestamp('2009-01-01') + pd.to_timedelta(d['code'] // 100 - 1, unit='D')
          + pd.to_timedelta((d['code'] % 100 - 1) * 30, unit='min'))
    out = {}
    for i, g in d.assign(ts=ts).groupby('id'):
        out[int(i)] = g.groupby('ts')['kwh'].mean().resample('30min').mean()
    return out

def load_cer():
    cache = f'cer_subset_{CER_HOMES}.pkl'
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    files = cer_files()
    series = cer_series(cer_read(files, cer_pick_ids(files)))
    pd.to_pickle(series, cache)
    return series

def cer_homes():
    for i, s in load_cer().items():
        yield L.make_ds('CER', i, s, 48, 53.35, -6.26, 'Europe/Dublin', 'IE', 715,
                        'weather_cer.csv', ('2009-01-01', '2010-12-31'))

_iter_orig = L.iter_homes
def iter_homes_all():
    yield from _iter_orig()
    if 'CER' in L.RUN_DATASETS:
        yield from cer_homes()
L.iter_homes = iter_homes_all

def cer_vs_shi(scores):
    """CER homes only: our RMSE gains next to Shi et al. (different target, so only the direction compares)."""
    sub = scores[scores['dataset'] == 'CER']
    if sub.empty:
        return
    RM = sub.pivot(index='home', columns='model', values='RMSE')
    print(f"\n===== CER ({len(RM)} homes): median RMSE gain %, daily totals =====\n  {SHI_REF}")
    for m in ('ENS Hedge', 'ENS mean (trees)', 'Chronos', 'NHiTS', 'LSTM'):
        if m not in RM:
            continue
        row = []
        for ref in ('ARIMA', 'SVR', 'LSTM'):
            if ref in RM and m != ref:
                g, p = L.compare(RM, m, ref)
                row.append(f"vs {ref} {g:+.1f}% (p={p:.3f})")
        print(f"  {m:<18s} " + " | ".join(row))

# ---------------------------------------------------------------- 4. day-ahead range + pinball
def pinball(y, q, tau):
    d = y - q
    return np.mean(np.maximum(tau * d, (tau - 1) * d))

def rolling_interval(F, point, scaled):
    """80% range from the residuals of earlier folds. scaled = residuals divided by the 7-day mean level."""
    y, blocks = F['y'], F['blocks']
    lv = F['regime']['mean_7d'].to_numpy()
    level = np.maximum(np.where(np.isnan(lv), np.nanmedian(lv), lv), 1e-3)
    lo, hi = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for fi, te in enumerate(blocks):
        if fi < 2:
            continue
        h = np.concatenate(blocks[:fi])
        r = (y[h] - point[h]) / (level[h] if scaled else 1.0)
        ql, qh = np.nanquantile(r, [0.1, 0.9])
        k = level[te] if scaled else 1.0
        lo[te], hi[te] = np.maximum(point[te] + ql * k, 0), point[te] + qh * k
    return lo, point, hi

def interval_metrics(y, lo, med, hi, scale):
    miss = (2 / 0.2) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    pin = np.mean([pinball(y, lo, .1), pinball(y, med, .5), pinball(y, hi, .9)])
    return dict(Coverage=np.mean((y >= lo) & (y <= hi)), Width_pct=100 * np.mean(hi - lo) / scale,
                Winkler_pct=100 * np.mean(hi - lo + miss) / scale, Pinball_pct=100 * pin / scale)

def range_rows(F, point):
    if len(F['blocks']) < 4:
        return []
    ev, y = np.concatenate(F['blocks'][2:]), F['y']
    methods = {'Constant': rolling_interval(F, point, False), 'Volatility-scaled': rolling_interval(F, point, True)}
    if 'chronos_q' in F:
        q = F['chronos_q']; methods['Chronos-Bolt (zero-shot)'] = (q['lo'], q['med'], q['hi'])
    rows = []
    for name, (lo, med, hi) in methods.items():
        r = interval_metrics(y[ev], lo[ev], med[ev], hi[ev], y[ev].mean())
        rows.append(dict(r, home=F['name'], dataset=F['dataset'], method=name))
    return rows

def print_range(R):
    cols = ['Coverage', 'Width_pct', 'Winkler_pct', 'Pinball_pct']
    print("\n===== DAY-AHEAD 80% RANGE (median over homes; target coverage 0.80) =====")
    print(R.groupby('method')[cols].median().round(3).to_string())
    print(R.groupby(['dataset', 'method'])['Coverage'].median().round(3).unstack().to_string())
    for m in ('Winkler_pct', 'Pinball_pct'):
        W = R.pivot(index='home', columns='method', values=m)
        try:
            p = wilcoxon(W['Volatility-scaled'], W['Constant'], alternative='less')[1]
        except Exception:
            p = np.nan
        print(f"  {m}: Volatility-scaled better than Constant in {int((W['Volatility-scaled'] < W['Constant']).sum())}/{len(W)} homes, p = {p:.4f}")

def plot_range(R, F, point):
    fig, ax = plt.subplots(1, 3, figsize=(20, 4.8), gridspec_kw={'width_ratios': [1, 1, 1.8]})
    order = list(R['method'].unique())
    for a, m, t in zip(ax[:2], ('Coverage', 'Winkler_pct'), ('Coverage of the 80% range', 'Winkler score (% of mean load)')):
        a.boxplot([R.loc[R['method'] == o, m].values for o in order], showmeans=True)
        a.set_xticks(range(1, len(order) + 1)); a.set_xticklabels(order, rotation=20, ha='right')
        a.set_title(t); a.grid(axis='y', alpha=0.3)
    ax[0].axhline(0.8, color='k', ls='--', lw=0.8)
    lo, med, hi = rolling_interval(F, point, True)
    sel = F['rows'][-90:]; x = F['idx'][sel]
    ax[2].fill_between(x, lo[sel], hi[sel], color='#FF6B35', alpha=0.25, label='80% range')
    ax[2].plot(x, F['y'][sel], 'k', lw=1.2, label='Actual'); ax[2].plot(x, point[sel], color='#FF6B35', label='Hedge forecast')
    ax[2].set_title(f"{F['name']}: last 90 test days"); ax[2].set_ylabel('kWh per day'); ax[2].legend(); ax[2].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig('range_forecast.png', dpi=150); plt.show()

def range_study(groups, ens_all):
    rows, fan = [], None
    for group in groups.values():
        for F, _ in group:
            if F['name'] in ens_all:
                rows += range_rows(F, ens_all[F['name']]['ENS Hedge'])
                if fan is None or F['name'] in L.DETAIL_HOMES:
                    fan = (F, ens_all[F['name']]['ENS Hedge'])
    R = pd.DataFrame(rows); R.to_csv('range_scores.csv', index=False)
    print_range(R); plot_range(R, *fan)

# ---------------------------------------------------------------- 5. pooling study and main
def pooling_study(scores):
    R2 = scores.pivot(index='home', columns='model', values='R2')
    RM = scores.pivot(index='home', columns='model', values='RMSE')
    names = [m for m in ('NHiTS', 'LSTM', 'LSTM single', 'Chronos', 'ARIMA', 'ENS mean (trees)', 'ENS Hedge') if m in R2]
    print("\n===== NEURAL / FOUNDATION PLAYERS (median over homes) =====")
    print(pd.DataFrame({'median R2': R2[names].median(), 'median RMSE': RM[names].median()}).round(3).to_string())
    for a, b in (('LSTM', 'LSTM single'), ('ENS Hedge', 'LSTM'), ('ENS mean (trees)', 'LSTM'),
                 ('ENS Hedge', 'ARIMA'), ('NHiTS', 'LSTM'), ('Chronos', 'ARIMA')):
        if a in RM and b in RM:
            g, p = L.compare(RM, a, b)
            print(f"  {a} vs {b}: median RMSE gain {g:+.2f}%, p = {p:.3f}, {a} better in {int((RM[a] < RM[b]).sum())}/{len(RM)} homes")

def evaluate_everything(groups):
    all_scores, w_rows, detail, ens_all = [], [], {}, {}
    for group in groups.values():
        for F, _ in group:
            try:
                ens, weights, paths = L.build_ensembles(F)
                sc = L.score_home(F, ens)
            except Exception as ex:
                print(f"[{F['name']}] failed: {ex}"); continue
            all_scores += sc; w_rows += L.weight_rows(F['name'], weights); ens_all[F['name']] = ens
            if F['name'] in L.DETAIL_HOMES:
                detail[F['name']] = (F, ens, paths)
            L.print_home_line(F, sc)
    return pd.DataFrame(all_scores), w_rows, detail, ens_all

def main():
    cer_ok = bool(cer_files())
    L.RUN_DATASETS = ['REFIT', 'UCI', 'OPSD'] + (['CER'] if cer_ok else [])
    print(f"CER files found: {len(cer_files())} | allocations: {cer_alloc_path()}")
    groups, pipe = L.collect_homes(), load_chronos()
    if pipe is not None and not chronos_works(pipe, next(iter(groups.values()))[0][0]):
        pipe = None
    for tag, group in groups.items():
        print(f"\n--- neural players for {tag} ({len(group)} homes) ---")
        L.attach_nn(group, tag); attach_lstm(group, tag)
        if pipe is not None:
            attach_chronos(pipe, group)
    L.NEURAL = ['NHiTS'] + (['Chronos'] if pipe is not None else [])
    L.PLAYERS = ['Trees', 'ARIMA'] + L.NEURAL
    L.BENCHMARKS = ['ARIMA', 'SVR', 'Ridge', 'LSTM']          # LSTM = baseline only, not an ensemble player
    base = [m for m in L.KEY_MODELS if m not in ('NHiTS', 'LSTM', 'Chronos')]
    i = base.index('RandomForest') + 1
    L.KEY_MODELS = base[:i] + L.NEURAL + ['LSTM'] + base[i:]
    scores, w_rows, detail, ens_all = evaluate_everything(groups)
    scores.to_csv('ensemble_scores.csv', index=False)
    for tag in scores['dataset'].unique():
        sub = scores[scores['dataset'] == tag]
        print(f"\n################ DATASET: {tag} ({sub['home'].nunique()} homes) ################")
        L.report(sub, [w for w in w_rows if w['home'] in set(sub['home'])])
    print("\n################ ALL HOMES POOLED ################")
    R2, RM, ensembles, singles, W = L.report(scores, w_rows)
    L.make_plots(scores, R2, RM, ensembles, singles, W, detail)
    pooling_study(scores); cer_vs_shi(scores); range_study(groups, ens_all)