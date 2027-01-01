"""Split conformal prediction for the load forecasts (absolute-residual score, one global quantile)."""
import numpy as np


def conformal_quantile(abs_resid, alpha=0.1):
    """Finite-sample corrected (1 - alpha) quantile of calibration residuals."""
    r = np.sort(np.asarray(abs_resid, float)); n = len(r)
    k = min(n, int(np.ceil((n + 1) * (1 - alpha))))
    return float(r[k - 1])


class SplitConformal:
    def __init__(self, alpha=0.1):
        self.alpha, self.q = alpha, None

    def fit(self, y_cal, pred_cal):
        self.q = conformal_quantile(np.abs(np.asarray(y_cal) - np.asarray(pred_cal)), self.alpha)
        return self

    def interval(self, pred):
        pred = np.asarray(pred, float)
        return np.clip(pred - self.q, 0, 100), np.clip(pred + self.q, 0, 100)


def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))
