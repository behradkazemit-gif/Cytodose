# Behrad project
"""Synthetic fluorescence microscopy generator (DAPI-like nuclei) with drug-dependent cell death.

Lets the whole pipeline be tested without real data. Ground-truth IC50 is known,
so we can verify the analysis recovers it.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.draw import ellipse


def hill(conc, top, bottom, ic50, h):
    return bottom + (top - bottom) / (1.0 + (conc / ic50) ** h)


def make_image(n_cells, size=512, rng=None, apoptotic_frac=0.0):
    """Render n_cells nuclei. Apoptotic nuclei are smaller and brighter (condensed)."""
    rng = rng or np.random.default_rng()
    img = np.zeros((size, size), dtype=float)
    placed = []
    attempts = 0
    while len(placed) < n_cells and attempts < n_cells * 30:
        attempts += 1
        r, c = rng.integers(20, size - 20, 2)
        if any((r - pr) ** 2 + (c - pc) ** 2 < 18 ** 2 for pr, pc in placed):
            # allow occasional touching nuclei so watershed has work to do
            if rng.random() > 0.08:
                continue
        placed.append((r, c))
        apop = rng.random() < apoptotic_frac
        ra, rb = (rng.uniform(5, 7), rng.uniform(5, 7)) if apop else (rng.uniform(8, 12), rng.uniform(7, 11))
        inten = rng.uniform(0.85, 1.0) if apop else rng.uniform(0.45, 0.8)
        rr, cc = ellipse(r, c, ra, rb, shape=img.shape, rotation=rng.uniform(0, np.pi))
        img[rr, cc] = np.maximum(img[rr, cc], inten)
    img = gaussian_filter(img, 1.5)
    yy, xx = np.mgrid[:size, :size]
    img += 0.06 * (xx / size) + gaussian_filter(rng.normal(0, 0.05, img.shape), 8) * 3  # uneven illumination
    img += rng.normal(0, 0.03, img.shape)                                              # sensor noise
    return np.clip(img, 0, 1)


def simulate_experiment(drugs=None, concs=None, replicates=3, n_control=160, seed=42):
    """Return list of dicts: drug, conc, replicate, image."""
    rng = np.random.default_rng(seed)
    drugs = drugs or {
        "Cisplatin":   dict(ic50=8.0,  h=1.4),
        "Doxorubicin": dict(ic50=1.2,  h=1.1),
        "DrugX (weak)": dict(ic50=60.0, h=1.0),
    }
    concs = concs if concs is not None else [0, 0.1, 0.3, 1, 3, 10, 30, 100]  # uM
    out = []
    for name, p in drugs.items():
        for c in concs:
            for rep in range(replicates):
                frac = 1.0 if c == 0 else hill(c, 1.0, 0.03, p["ic50"], p["h"])
                n = max(1, int(rng.normal(n_control * frac, n_control * 0.05 * max(frac, .2))))
                apop = 0.0 if c == 0 else min(0.7, 0.5 * (1 - frac))
                out.append(dict(drug=name, conc=float(c), replicate=rep + 1,
                                image=make_image(n, rng=rng, apoptotic_frac=apop), true_n=n))
    return out
