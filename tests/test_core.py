# Behrad project
import numpy as np

from cytodose.doseresponse import fit_hill
from cytodose.pipeline import analyze_images, add_viability
from cytodose.segment import segment_nuclei
from cytodose.simulate import make_image, simulate_experiment


def test_hill_fit_recovers_known_ic50():
    doses = np.array([0.1, 0.3, 1, 3, 10, 30, 100], dtype=float)
    true_ic50 = 8.0
    viability = 0.03 + 0.97 / (1 + (doses / true_ic50) ** 1.25)
    fit = fit_hill(doses, viability, n_boot=80)
    assert abs(fit["ic50"] - true_ic50) < 0.2
    assert fit["r2"] > 0.99


def test_empty_image_has_zero_nuclei():
    result = segment_nuclei(np.zeros((128, 128), dtype=float))
    assert result.count == 0


def test_pipeline_creates_viability_values():
    records = simulate_experiment(
        drugs={"TestDrug": {"ic50": 5.0, "h": 1.2}},
        concs=[0, 0.1, 1, 10, 100],
        replicates=2,
        n_control=50,
        seed=7,
    )
    counts, _ = analyze_images(records)
    result = add_viability(counts)
    assert len(result) == 10
    assert result["viability"].notna().all()
    assert (result.loc[result.conc == 0, "viability"] > 0).all()
