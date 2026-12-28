# Behrad project
"""Plots + PDF report."""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import segmentation
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib import colors
from .doseresponse import hill4


def plot_dose_response(df, fits, path=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for drug, g in df.groupby("drug"):
        m = g[g.conc > 0].groupby("conc").viability.agg(["mean", "std"]).reset_index()
        ax.errorbar(m.conc, m["mean"] * 100, yerr=m["std"] * 100, fmt="o", capsize=3, label=drug)
        f = fits.loc[drug]
        if np.isfinite(f.get("ic50", np.nan)):
            xs = np.logspace(np.log10(m.conc.min()), np.log10(m.conc.max()), 200)
            line, = ax.plot(xs, hill4(xs, f.bottom, f.top, f.ic50, f.hill) * 100, "-", alpha=.8)
            ax.axvline(f.ic50, color=line.get_color(), ls=":", alpha=.5)
    ax.axhline(50, color="gray", lw=.8)
    ax.set_xscale("log"); ax.set_xlabel("Concentration (µM)"); ax.set_ylabel("Viability (% of control)")
    ax.set_title("Dose-response curves (4-parameter Hill fit)"); ax.legend(); ax.set_ylim(-5, 125)
    fig.tight_layout()
    if path: fig.savefig(path, dpi=150)
    return fig


def overlay(img, labels):
    rgb = np.dstack([img] * 3)
    return segmentation.mark_boundaries(np.clip(rgb, 0, 1), labels, color=(1, 0.2, 0.2))


def plot_qc(records, segs, idxs, path=None):
    fig, axes = plt.subplots(2, len(idxs), figsize=(3.2 * len(idxs), 6.4))
    for k, i in enumerate(idxs):
        r = records[i]
        axes[0, k].imshow(r["image"], cmap="gray"); axes[0, k].set_title(f'{r["drug"]}\n{r["conc"]} µM', fontsize=9)
        axes[1, k].imshow(overlay(r["image"], segs[i])); axes[1, k].set_title(f"n = {segs[i].max()}", fontsize=9)
        for a in axes[:, k]: a.axis("off")
    fig.tight_layout()
    if path: fig.savefig(path, dpi=130)
    return fig


def build_pdf(path, df, fits, dr_png, qc_png, anova=None):
    ss = getSampleStyleSheet()
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)
    el = [Paragraph("CytoDose - Cytotoxicity Analysis Report", ss["Title"]),
          Paragraph(f"{len(df)} images analysed, {df.drug.nunique()} compounds.", ss["Normal"]), Spacer(1, 12),
          Paragraph("1. IC50 summary", ss["Heading2"])]
    rows = [["Drug", "IC50 (µM)", "95% CI", "Hill slope", "R²"]]
    for d, f in fits.iterrows():
        rows.append([d, f"{f.ic50:.2f}", f"{f.ic50_lo:.2f} - {f.ic50_hi:.2f}", f"{f.hill:.2f}", f"{f.r2:.3f}"])
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), .5, colors.grey)]))
    el += [t, Spacer(1, 12), Paragraph("2. Dose-response curves", ss["Heading2"]), Image(dr_png, 15*cm, 9.6*cm)]
    if anova:
        el += [Paragraph(f"3. Drug comparison at {anova['conc']} µM", ss["Heading2"]),
               Paragraph(f"One-way ANOVA: F = {anova['F']:.2f}, p = {anova['p']:.2e}. Tukey HSD:", ss["Normal"])]
        rows = [["Drug A", "Drug B", "adj. p"]] + [[r.a, r.b, f"{r.p_adj:.4f}"] for r in anova["pairs"].itertuples()]
        t2 = Table(rows, hAlign="LEFT"); t2.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.grey)]))
        el.append(t2)
    el += [PageBreak(), Paragraph("4. Segmentation quality control", ss["Heading2"]), Image(qc_png, 17*cm, 8.5*cm),
           Spacer(1, 10), Paragraph("Research/educational tool - not for clinical decisions.", ss["Italic"])]
    doc.build(el)
