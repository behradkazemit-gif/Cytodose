# Behrad project
"""Dose-response fitting (4-parameter Hill / logistic) with bootstrap CI for IC50."""
import numpy as np
from scipy.optimize import curve_fit


def hill4(x, bottom, top, ic50, h):
    return bottom + (top - bottom) / (1.0 + (x / ic50) ** h)


def fit_hill(conc, viab, n_boot=300, seed=0):
    conc, viab = np.asarray(conc, float), np.asarray(viab, float)
    m = conc > 0
    x, y = conc[m], viab[m]
    p0 = [max(0, y.min()), min(1.2, y.max()), float(np.median(x)), 1.0]
    bounds = ([-0.2, 0.5, x.min() / 100, 0.2], [0.5, 1.5, x.max() * 100, 6])
    popt, _ = curve_fit(hill4, x, y, p0=p0, bounds=bounds, maxfev=20000)
    rng = np.random.default_rng(seed)
    ics = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        try:
            pb, _ = curve_fit(hill4, x[idx], y[idx], p0=popt, bounds=bounds, maxfev=5000)
            ics.append(pb[2])
        except Exception:
            pass
    lo, hi = (np.percentile(ics, [2.5, 97.5]) if len(ics) > 20 else (np.nan, np.nan))
    pred = hill4(x, *popt)
    ss_res, ss_tot = np.sum((y - pred) ** 2), np.sum((y - y.mean()) ** 2)
    return dict(bottom=popt[0], top=popt[1], ic50=popt[2], hill=popt[3],
                ic50_lo=lo, ic50_hi=hi, r2=1 - ss_res / ss_tot if ss_tot else np.nan)
