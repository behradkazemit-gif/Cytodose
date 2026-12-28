# CytoDose
# Behrad project

CytoDose is an educational image-analysis demo for estimating cell viability from fluorescence microscopy images.

## What the program does
1. Creates a reproducible synthetic microscopy dataset (72 images, 3 compounds).
2. Corrects uneven background illumination.
3. Detects nuclei and separates touching objects using watershed segmentation.
4. Counts nuclei and calculates viability relative to the untreated control for each compound.
5. Fits a four-parameter Hill dose-response curve and estimates IC50 with a bootstrap 95% confidence interval.
6. Compares compounds at 10 µM using one-way ANOVA and Tukey HSD.
7. Saves tables, plots, and a PDF report in `outputs/`.

## Run the demo
Use Python 3.10 or newer. Open this folder in VS Code, then open a terminal in the folder that contains `run_demo.py`.

Windows:
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_demo.py
```

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_demo.py
```

When it finishes, look in `outputs/`. The main report is `outputs/CytoDose_report.pdf`.

## Optional graphical interface
```bash
streamlit run app.py
```
The Streamlit app can run the simulated demo or accept image files named like `Drug_10_1.png`. The fields mean compound, concentration in µM, and replicate number. Include untreated controls with concentration `0`.

## Tests
```bash
python -m pip install pytest
python -m pytest -q
```

## Important limitations
- The included demo data are simulated, not measurements from a real cell experiment.
- The reported IC50 values therefore demonstrate that the analysis pipeline can recover the parameters used to generate the synthetic data. They are not experimental evidence about real compounds.
- Segmentation and morphology thresholds may need adjustment for real images, staining conditions, microscope settings, and cell types.
- The apoptosis-like morphology score is a simple heuristic. It is not a validated apoptosis assay.
- This project is for research/education and must not be used for clinical decisions.
