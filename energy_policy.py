"""O-RAN Non-RT RIC energy-saving rApp: policy simulator.

Assumptions (stated, not measured): a cell has two carriers. When the secondary carrier
sleeps the cell uses SLEEP_POWER of its normal power (a 40% saving) and can serve only
HALF of its PRB capacity. A violation is an hour where the actual load exceeds that half.
"""
import numpy as np
import pandas as pd

SLEEP_POWER = 0.60        # relative power while asleep (assumption)
CAPACITY_ASLEEP = 50.0    # % PRB that remains usable while asleep (assumption)


def decide_sleep(pred_prb_1h, anomaly_flag, tau_sleep):
    """Sleep the secondary carrier only if next-hour load is forecast below tau and the cell looks healthy."""
    return (np.asarray(pred_prb_1h) < tau_sleep) & ~np.asarray(anomaly_flag).astype(bool)


def evaluate(actual_prb_1h, sleep):
    actual, sleep = np.asarray(actual_prb_1h, float), np.asarray(sleep).astype(bool)
    energy_awake = len(actual) * 1.0
    energy_used = np.where(sleep, SLEEP_POWER, 1.0).sum()
    violations = (sleep & (actual > CAPACITY_ASLEEP)).sum()
    return dict(energy_saved_pct=float((1 - energy_used / energy_awake) * 100.0),
                sleep_hours_pct=float(sleep.mean() * 100.0),
                sla_violation_pct_of_sleep_hours=float(violations / max(1, sleep.sum()) * 100.0),
                sla_violation_pct_of_all_hours=float(violations / len(actual) * 100.0),
                violations=int(violations))


def sweep(actual_prb_1h, pred_prb_1h, anomaly_flag, taus):
    rows = []
    for t in taus:
        r = evaluate(actual_prb_1h, decide_sleep(pred_prb_1h, anomaly_flag, t)); r["tau_sleep"] = float(t); rows.append(r)
    return pd.DataFrame(rows)
