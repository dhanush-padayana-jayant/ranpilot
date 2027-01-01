"""Isolation Forest anomaly detector with a cost-sensitive alert threshold."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ANOM_FEATURES = ["prb_util", "active_users", "dl_throughput_mbps", "tput_per_user", "prb_z_to_date",
                 "hour_sin", "hour_cos", "is_weekend"]


def fit_detector(train: pd.DataFrame, seed=42):
    # unsupervised: labels are NOT used for fitting
    return IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=2).fit(train[ANOM_FEATURES])


def scores(model, df):
    return -model.score_samples(df[ANOM_FEATURES])   # higher = more anomalous


def total_cost(y_true, alert, cost_miss=10.0, cost_false=1.0):
    y_true, alert = np.asarray(y_true).astype(bool), np.asarray(alert).astype(bool)
    miss = (y_true & ~alert).sum(); false = (~y_true & alert).sum()
    return float(cost_miss * miss + cost_false * false), int(miss), int(false)


def pick_threshold(y_val, s_val, cost_miss=10.0, cost_false=1.0, grid=400):
    """Threshold on the validation scores that minimises the cost matrix."""
    cands = np.quantile(s_val, np.linspace(0.5, 0.9999, grid))
    costs = [total_cost(y_val, s_val >= t, cost_miss, cost_false)[0] for t in cands]
    return float(cands[int(np.argmin(costs))])
