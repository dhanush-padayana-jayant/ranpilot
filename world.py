"""The simulated network the copilot operates: KPIs, forecasts with conformal intervals, anomaly scores.

Everything the agent may look at is precomputed per (cell, hour) from information available at that hour.
The hidden truth (next-hour / next-day load, injected-fault labels) is stored separately and is only
reachable through `Network.truth`, which tools never call.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import lightgbm as lgb

import data_gen, pipeline, forecaster, anomaly
from pipeline import FEATURES
from conformal import SplitConformal, coverage

CAPACITY_ASLEEP = 50.0   # % PRB usable while the secondary carrier sleeps (assumption, same as the rApp repo)


@dataclass
class Network:
    table: pd.DataFrame
    test_start: pd.Timestamp
    threshold: float
    alpha: float
    stats: dict = field(default_factory=dict)
    _obs: dict = field(default_factory=dict, repr=False)
    _truth: dict = field(default_factory=dict, repr=False)

    @classmethod
    def build(cls, n_cells=40, n_days=84, seed=42, alpha=0.1):
        kp = data_gen.generate(n_cells=n_cells, n_days=n_days, seed=seed)
        df = pipeline.build_features(kp)
        _, test_start = forecaster.time_splits(df.ts)
        val_start = test_start - pd.Timedelta(days=14)
        tr = df[df.ts < val_start - pd.Timedelta(hours=24)]
        va = df[(df.ts >= val_start) & (df.ts < test_start - pd.Timedelta(hours=24))]
        te = df[df.ts >= test_start].copy()
        stats = {}
        for h, tgt in ((1, "y_1h"), (24, "y_24h")):
            m = lgb.LGBMRegressor(**forecaster.PARAMS).fit(tr.dropna(subset=[tgt])[FEATURES], tr.dropna(subset=[tgt])[tgt])
            v = va.dropna(subset=[tgt]); pv = np.clip(m.predict(v[FEATURES]), 0, 100)
            cf = SplitConformal(alpha).fit(v[tgt], pv)
            p = np.clip(m.predict(te[FEATURES]), 0, 100); lo, hi = cf.interval(p)
            te[f"pred_{h}h"], te[f"lo_{h}h"], te[f"hi_{h}h"] = p, lo, hi
            ok = te[tgt].notna()
            stats[f"coverage_{h}h"] = coverage(te.loc[ok, tgt], lo[ok.values], hi[ok.values])
            stats[f"interval_halfwidth_{h}h"] = cf.q
            stats[f"smape_{h}h"] = forecaster.smape(te.loc[ok, tgt], p[ok.values])
        det = anomaly.fit_detector(tr)
        s_va = anomaly.scores(det, va); thr = anomaly.pick_threshold(va.is_anomaly.values, s_va)
        te["anom_score"] = anomaly.scores(det, te)
        net = cls(te.reset_index(drop=True), test_start, float(thr), alpha, stats)
        net._index()
        return net

    def _index(self):
        obs_cols = ["prb_util", "active_users", "dl_throughput_mbps", "tput_per_user", "prb_z_to_date", "dow",
                    "pred_1h", "lo_1h", "hi_1h", "pred_24h", "lo_24h", "hi_24h", "anom_score"]
        for r in self.table[["cell_id", "ts", *obs_cols]].itertuples(index=False):
            self._obs[(r.cell_id, r.ts)] = r._asdict()
        for r in self.table[["cell_id", "ts", "y_1h", "y_24h", "is_anomaly"]].itertuples(index=False):
            self._truth[(r.cell_id, r.ts)] = r._asdict()

    # ---- what tools may read ----
    def observe(self, cell_id, ts):
        key = (cell_id, pd.Timestamp(ts))
        if key not in self._obs:
            raise KeyError(f"no data for {cell_id} at {ts}")
        return self._obs[key]

    # ---- evaluation only ----
    def truth(self, cell_id, ts):
        return self._truth[(cell_id, pd.Timestamp(ts))]

    def keys(self):
        return list(self._obs.keys())
