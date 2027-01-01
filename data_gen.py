"""Synthetic cell-tower KPI generator (hourly).

The real Telecom Italia / operator datasets are not reachable from where this was
built, so this generates cell KPIs with a known structure: daily and weekly cycles,
three cell types, noise, and injected faults. Everything downstream (SQL features,
forecasting, anomaly detection, sleep policy) is therefore tested against data whose
truth is known, and results describe this simulation, not a real network.
"""
import numpy as np
import pandas as pd

CELL_TYPES = ("business", "residential", "mixed")


def daily_profile(kind, hour, weekend):
    h = hour
    if kind == "business":
        base = 0.15 + 0.65 * np.exp(-0.5 * ((h - 13) / 3.2) ** 2)
        return base * (0.35 if weekend else 1.0) + 0.04
    if kind == "residential":
        base = 0.12 + 0.55 * np.exp(-0.5 * ((h - 21) / 3.0) ** 2) + 0.15 * np.exp(-0.5 * ((h - 8) / 2.0) ** 2)
        return base * (1.15 if weekend else 1.0)
    base = 0.14 + 0.35 * np.exp(-0.5 * ((h - 13) / 3.5) ** 2) + 0.35 * np.exp(-0.5 * ((h - 20) / 2.8) ** 2)
    return base


def generate(n_cells=40, n_days=84, seed=42, anomaly_rate=0.004):
    rng = np.random.RandomState(seed)
    ts = pd.date_range("2026-01-05", periods=n_days * 24, freq="h")  # starts on a Monday
    rows = []
    for c in range(n_cells):
        kind = CELL_TYPES[c % 3]
        scale = rng.uniform(0.7, 1.3)
        users_cap = rng.randint(120, 300)
        prof = np.array([daily_profile(kind, t.hour, t.dayofweek >= 5) for t in ts]) * scale
        weekly_trend = 1.0 + 0.0005 * np.arange(len(ts)) / 24.0
        noise = rng.normal(0, 0.035, len(ts))
        load = np.clip(prof * weekly_trend + noise, 0.01, 0.98)
        prb = load * 100.0
        users = np.maximum(1, (load * users_cap * rng.uniform(0.9, 1.1, len(ts))).round())
        per_user_mbps = rng.uniform(8, 14) * (1.0 - 0.55 * load) * rng.uniform(0.92, 1.08, len(ts))
        tput = users * per_user_mbps / 4.0
        anomaly = np.zeros(len(ts), dtype=int)
        # silent degradation: throughput collapses while users and PRB look normal
        i = 0
        while i < len(ts):
            if rng.rand() < anomaly_rate:
                dur = rng.randint(3, 10)
                kindf = rng.choice(["silent", "outage"], p=[0.7, 0.3])
                sl = slice(i, min(len(ts), i + dur))
                if kindf == "silent":
                    tput[sl] *= rng.uniform(0.05, 0.25)
                else:
                    tput[sl] = 0.0
                    users[sl] = 0
                    prb[sl] = 0.0
                anomaly[sl] = 1
                i += dur
            i += 1
        rows.append(pd.DataFrame({"cell_id": f"cell_{c:03d}", "cell_type": kind, "ts": ts,
                                  "prb_util": prb.round(2), "dl_throughput_mbps": tput.round(2),
                                  "active_users": users.astype(int), "is_anomaly": anomaly}))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    df = generate()
    df.to_parquet("cell_kpis.parquet", index=False)
    print(df.shape, df.is_anomaly.mean())
