# Behrad project
"""python run_demo.py  ->  simulates an experiment, analyses it, writes outputs/."""

import os
from cytodose.simulate import simulate_experiment
from cytodose.pipeline import analyze_images, add_viability, fit_all, compare_drugs
from cytodose.report import plot_dose_response, plot_qc, build_pdf

os.makedirs("outputs", exist_ok=True)
records = simulate_experiment()
df, segs = analyze_images(records)
df = add_viability(df)
fits = fit_all(df)
df.to_csv("outputs/counts.csv", index=False)
fits.to_csv("outputs/ic50.csv")

true = {"Cisplatin": 8.0, "Doxorubicin": 1.2, "DrugX (weak)": 60.0}
print("Counting accuracy: mean |error| = %.1f%%" % (100 * ((df.cell_count - df.true_n).abs() / df.true_n).mean()))
print("\nIC50 recovery (uM):")
for d, f in fits.iterrows():
    print(f"  {d:14s} true={true[d]:6.1f}  fitted={f.ic50:6.2f}  95%CI=({f.ic50_lo:.2f}, {f.ic50_hi:.2f})  R2={f.r2:.3f}")

plot_dose_response(df, fits, "outputs/dose_response.png")
idx = [i for i, r in enumerate(records) if r["drug"] == "Cisplatin" and r["replicate"] == 1 and r["conc"] in (0, 3, 10, 100)]
plot_qc(records, segs, idx, "outputs/qc.png")
an = compare_drugs(df, 10.0)
if an: print("\nANOVA @10uM: F=%.1f p=%.2e" % (an["F"], an["p"])); print(an["pairs"].to_string(index=False))
build_pdf("outputs/CytoDose_report.pdf", df, fits, "outputs/dose_response.png", "outputs/qc.png", an)
print("\nDone -> outputs/")
