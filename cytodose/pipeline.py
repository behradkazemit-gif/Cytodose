# Behrad project
"""End-to-end: images -> counts -> normalized viability -> IC50 -> statistics."""
import numpy as np
import pandas as pd
from scipy import stats
from .segment import segment_nuclei
from .doseresponse import fit_hill


def analyze_images(records, **seg_kw):
    """records: iterable of dict(drug, conc, replicate, image). Returns (df, segmentations)."""
    rows, segs = [], {}
    for i, r in enumerate(records):
        s = segment_nuclei(r["image"], **seg_kw)
        segs[i] = s.labels
        rows.append(dict(drug=r["drug"], conc=r["conc"], replicate=r["replicate"],
                         cell_count=s.count, **s.features, **({"true_n": r["true_n"]} if "true_n" in r else {})))
    return pd.DataFrame(rows), segs


def add_viability(df):
    """Viability % = count / mean control count (conc==0) of the same drug."""
    df = df.copy()
    ctrl = df[df.conc == 0].groupby("drug").cell_count.mean()
    df["viability"] = df.apply(lambda r: r.cell_count / ctrl[r.drug], axis=1)
    return df


def fit_all(df):
    out = []
    for drug, g in df.groupby("drug"):
        try:
            f = fit_hill(g.conc.values, g.viability.values)
        except Exception as e:
            f = dict(ic50=np.nan, error=str(e))
        out.append(dict(drug=drug, **f))
    return pd.DataFrame(out).set_index("drug")


def compare_drugs(df, conc):
    """One-way ANOVA + Tukey HSD between drugs at a given concentration."""
    sub = df[df.conc == conc]
    groups = [g.viability.values for _, g in sub.groupby("drug")]
    names = [n for n, _ in sub.groupby("drug")]
    if len(groups) < 2 or any(len(g) < 2 for g in groups):
        return None
    f, p = stats.f_oneway(*groups)
    tuk = stats.tukey_hsd(*groups)
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append(dict(a=names[i], b=names[j], p_adj=float(tuk.pvalue[i, j])))
    return dict(conc=conc, F=float(f), p=float(p), pairs=pd.DataFrame(pairs))
