"""LightGBM multi-horizon forecaster with expanding-window time-series CV and MLflow logging."""
import numpy as np
import pandas as pd
import lightgbm as lgb

from pipeline import FEATURES

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.9, random_state=42, verbose=-1, n_jobs=2)


def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    den = (np.abs(y) + np.abs(p)) / 2.0
    ok = den > 1e-9
    return float(np.mean(np.abs(y - p)[ok] / den[ok]) * 100.0)


def seasonal_baseline(df, horizon):
    """Same hour last week, using only information available at time t:
    the value at t + h - 168 is known at t for h <= 168. Built with shift() on the time-ordered data."""
    s = df.sort_values(["cell_id", "ts"]).groupby("cell_id")["prb_util"].shift(168 - horizon)
    return s.reindex(df.index)


def time_splits(ts, n_folds=4, test_days=14, val_days=7):
    """Expanding-window folds over days, then a final untouched test period.
    Returns (list of (train_end, val_end)), test_start."""
    last = ts.max().normalize() + pd.Timedelta(days=1)
    test_start = last - pd.Timedelta(days=test_days)
    folds = []
    for k in range(n_folds, 0, -1):
        val_end = test_start - pd.Timedelta(days=val_days * (k - 1))
        folds.append((val_end - pd.Timedelta(days=val_days), val_end))
    return folds, test_start


def cv_scores(df, target, horizon, folds, gap_hours):
    out = []
    for tr_end, va_end in folds:
        # purge the last `gap_hours` of training: their targets reach into the validation period
        tr = df[(df.ts < tr_end - pd.Timedelta(hours=gap_hours))].dropna(subset=[target])
        va = df[(df.ts >= tr_end) & (df.ts < va_end)].dropna(subset=[target])
        m = lgb.LGBMRegressor(**PARAMS).fit(tr[FEATURES], tr[target])
        p = m.predict(va[FEATURES])
        base = seasonal_baseline(df, horizon).loc[va.index]
        ok = base.notna()
        out.append(dict(smape_model=smape(va[target], p), smape_base=smape(va[target][ok], base[ok]),
                        mae_model=float(np.mean(np.abs(va[target] - p))), mae_base=float(np.mean(np.abs(va[target][ok] - base[ok])))))
    return pd.DataFrame(out)


def fit_and_test(df, target, horizon, test_start, gap_hours):
    tr = df[df.ts < test_start - pd.Timedelta(hours=gap_hours)].dropna(subset=[target])
    te = df[df.ts >= test_start].dropna(subset=[target])
    m = lgb.LGBMRegressor(**PARAMS).fit(tr[FEATURES], tr[target])
    p = np.clip(m.predict(te[FEATURES]), 0, 100)
    base = seasonal_baseline(df, horizon).loc[te.index]
    ok = base.notna()
    res = dict(horizon_h=horizon, n_test=len(te),
               smape_model=smape(te[target], p), smape_base=smape(te[target][ok], base[ok]),
               mae_model=float(np.mean(np.abs(te[target] - p))), mae_base=float(np.mean(np.abs(te[target][ok] - base[ok]))))
    return m, res, te.assign(pred=p)
