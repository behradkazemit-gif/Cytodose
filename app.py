# Behrad project
"""Streamlit UI. Run with: streamlit run app.py"""

import io, warnings
import numpy as np, pandas as pd, streamlit as st
from skimage import io as skio, color
from cytodose.simulate import simulate_experiment
from cytodose.pipeline import analyze_images, add_viability, fit_all, compare_drugs
from cytodose.report import plot_dose_response, plot_qc, build_pdf

st.set_page_config(page_title="CytoDose", layout="wide")
st.title("🧪 CytoDose - Cytotoxicity & Dose-Response Analyzer")
st.caption("Nuclei counting → viability → Hill-curve IC50 → statistics → PDF report. Educational/research use only.")

mode = st.sidebar.radio("Data source", ["Simulated demo", "Upload images"])
min_area = st.sidebar.slider("Min nucleus area (px)", 10, 100, 25)
min_dist = st.sidebar.slider("Watershed min distance", 3, 15, 6)
kw = dict(min_area=min_area, min_distance=min_dist)

records = []
if mode == "Simulated demo":
    if st.sidebar.button("Run simulated experiment", type="primary"):
        with st.spinner("Simulating + analysing..."):
            records = simulate_experiment()
else:
    st.sidebar.write("File name format: `Drug_conc_rep.png` e.g. `Cisplatin_10_1.png` (control: conc 0)")
    files = st.sidebar.file_uploader("Microscopy images", type=["png", "jpg", "jpeg", "tif", "tiff"], accept_multiple_files=True)
    for f in files or []:
        try:
            drug, conc, rep = f.name.rsplit(".", 1)[0].split("_")
            im = skio.imread(io.BytesIO(f.read()))
            im = color.rgb2gray(im[..., :3]) if im.ndim == 3 else im.astype(float)
            im = (im - im.min()) / (np.ptp(im) + 1e-9)
            records.append(dict(drug=drug, conc=float(conc), replicate=int(rep), image=im))
        except Exception:
            st.warning(f"Skipped {f.name}: name must be Drug_conc_rep.ext")

if records:
    df, segs = analyze_images(records, **kw)
    df = add_viability(df)
    fits = fit_all(df)
    c1, c2 = st.columns([3, 2])
    with c1: st.pyplot(plot_dose_response(df, fits))
    with c2:
        st.subheader("IC50 (µM)")
        st.dataframe(fits[["ic50", "ic50_lo", "ic50_hi", "hill", "r2"]].round(3))
        concs = sorted(df.conc.unique())
        cc = st.selectbox("Compare drugs at concentration", [c for c in concs if c > 0], index=min(5, len(concs) - 2))
        an = compare_drugs(df, cc)
        if an:
            st.write(f"ANOVA F={an['F']:.1f}, p={an['p']:.2e}"); st.dataframe(an["pairs"].round(5))
    st.subheader("Segmentation QC")
    idx = list(range(0, len(records), max(1, len(records) // 4)))[:4]
    st.pyplot(plot_qc(records, segs, idx))
    st.subheader("Morphology (apoptosis-like fraction)")
    st.line_chart(df.groupby(["conc", "drug"]).apoptotic_frac.mean().unstack())
    st.download_button("Download counts CSV", df.to_csv(index=False), "counts.csv")
    if st.button("Build PDF report"):
        plot_dose_response(df, fits, "dr.png"); plot_qc(records, segs, idx, "qc.png")
        build_pdf("report.pdf", df, fits, "dr.png", "qc.png", an)
        st.download_button("Download report.pdf", open("report.pdf", "rb"), "CytoDose_report.pdf")
else:
    st.info("Choose a data source in the sidebar to start.")
