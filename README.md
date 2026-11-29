# MOF gas sensing: machine-learning analysis of COCl2 adsorption

Supervised regression on DFT-derived descriptors of phosgene (COCl2) adsorption
on Cu2-BTC and its Ir, Ni, Pd and Pt substituted analogues, at two binding sites
(@Cl and @O), giving 10 adsorption complexes.

Targets: adsorption energy (eV), sensitivity (%), and recovery time log10(tau)
at 298 K and 400 K.

## Contents

| File | Purpose |
|---|---|
| `mof_cocl2_ml_pipeline.py` | Main pipeline: dataset, models with LOO and leave-one-MOF-out CV, baselines, uncertainty, four figures. |
| `archive/mof_cocl2_ml_pipeline_original.py` | Original pipeline as first submitted, kept for reference. |
| `supplementary_validation_checks.py` | Diagnostics: scaler placement, leakage and identity checks, ablation, framework variance share, descriptor group and ranking stability analysis. |
| `data/mof_cocl2_dataset.csv` | The 10-row dataset with all 51 columns (raw and derived). |
| `requirements.txt` / `requirements-lock.txt` | Dependencies (flexible / exact versions). |

## Setup (VS Code, any OS)

Requires Python 3.10 or newer.

```bash
git clone <your-repo-url>
cd mof-cocl2-ml
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

In VS Code: `Ctrl+Shift+P` > "Python: Select Interpreter" > choose `.venv`.

## Run

```bash
python mof_cocl2_ml_pipeline.py            # figures open in windows; PNGs saved next to the script
python supplementary_validation_checks.py  # reproduces the numbers in the reviewer response
```

To run without windows opening (headless): set `MPLBACKEND=Agg`
(PowerShell: `$env:MPLBACKEND="Agg"`; bash: `MPLBACKEND=Agg python ...`).

## Notes on validation

The dataset has 10 observations, so results are exploratory. The two sites of each
framework are near duplicates; leave-one-MOF-out is the stricter test. See the
output of `supplementary_validation_checks.py`.


