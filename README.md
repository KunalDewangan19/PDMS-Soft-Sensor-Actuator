# PDMS-Based Soft Sensors & Pneumatic Actuators: Multiphysics Simulation, Closed-Loop Co-Simulation, Machine Learning Surrogates & Multi-Objective Inverse Design

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-0B4F6C.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2A9D8F.svg)](LICENSE)
[![Status: SCI Q1 Submission Bundle](https://img.shields.io/badge/Status-Reproducible%20Research-D62828.svg)]()

Pure-Python, zero-commercial-FEA multiphysics modeling, closed-loop feedback control, explainable machine learning surrogate benchmarking, and `pymoo` NSGA-II multi-objective inverse design repository for **16 PDMS, silicone elastomer, blend, and functional nanocomposite formulations** coupled with microstructured capacitive pressure sensors, piezoresistive strain sensors, and PneuNet soft bending actuators.

> **Note:** Per journal/repository packaging hygiene, manuscript documents (`.docx`) and the standalone executed Jupyter notebook (`.ipynb`) are distributed separately from this clean source-code and data repository.

---

## Repository Structure

```text
github_submission/
├── pdms_physics_models.py          # Constitutive, viscoelastic, EMT, sensor, PneuNet & control library
├── pdms_ml_optimization.py         # LHS (N=4,000), 8 ML models, 5-fold CV, UQ, LOMO, SHAP, Sobol & NSGA-II
├── pdms_visualizations.py          # 300 DPI publication figure & 2D/3D animation engine
├── pdms_multiphysics_pipeline.py   # Master CLI script reproducing every output end-to-end
├── requirements.txt                # Reproducible Python dependencies
├── LICENSE                         # MIT License
├── .gitignore
├── data/                           # Generated datasets & Pareto frontier CSVs
│   ├── material_library_16_formulations.csv
│   ├── pdms_lhs_dataset_4000.csv
│   └── nsgaii_pareto_front.csv
├── tables/                         # All CSV tables (T1–T14, TS1–TS7) + unified Excel workbook
├── results/
│   └── master_results_summary.json # Machine-readable quantitative metrics & automated audit
├── figures/                        # Graphical Abstract + Main Figs 01–12 + Supp Figs S1–S6 (300 DPI)
└── animations/                     # 4 geometrically accurate 2D/3D animations (.gif and .mp4)
```

---

## Quick Start

```bash
git clone <repository-url>
cd github_submission
pip install -r requirements.txt
python pdms_multiphysics_pipeline.py
```

Running `pdms_multiphysics_pipeline.py` deterministically (fixed `SEED = 42`) reproduces:
- **16-material PDMS/elastomer/nanocomposite library** (`Neat Sylgard 184` cure-T & stoichiometry series, `Sylgard 184:527` blends, `Ecoflex 00-30/00-50`, `Dragon Skin 10/30`, `MWCNT/PDMS`, `GNP/PDMS`, `CB/PDMS`, `AgNW/PDMS`, and `BaTiO₃/PDMS`)
- **22 literature calibration & held-out validation benchmarks** (`Johnston et al., 2014`; `Wang et al., 2014`; `Palchesko et al., 2012`; `Mannsfeld et al., 2010`; `Yu & Fu, 2023`; `Lv et al., 2025`)
- **4-controller closed-loop co-simulation** (`Open-Loop FF`, `PID`, `FF-PID-AW`, `SMC`) across 6 elastomer formulations, 4 embedded sensor modalities, payload disturbances (`0.5–2.0 N`), and instrumentation noise (`0.2–3.0%`)
- **Leak-free 70/15/15 ML benchmark & 5-fold CV** across 8 model families (`Poly-Ridge`, `SVR`, `Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`, `GPR (Matérn)`, `PyTorch ResMLP` with MC-Dropout), LOMO extrapolation, SHAP, Saltelli–Jansen Sobol indices, and `pymoo` NSGA-II Pareto inverse design
- **19 publication-grade PNG figures (300 DPI)** and **4 synchronized 2D/3D animations (`.gif` + `.mp4`)**

---

## Key Citation Attribution Corrections

During peer-review auditing of the initial prototype workflow:
- DOI `10.3390/act12080314` is correctly attributed to **Y. Yu and T. Fu (2023)** (*Actuators*, 12(8):314).
- DOI `10.1186/s44147-025-00704-x` is correctly attributed to **Y. Lv et al. (2025)** (*J. Eng. Appl. Sci.*, 72:129).
- Stoichiometry ratios (`5:1`, `15:1`, `20:1`) are attributed to **Z. Wang, A. A. Volinsky, and N. D. Gallant (2014)** (*J. Appl. Polym. Sci.*, 131:41050) rather than Johnston et al. (2014) (which studied `10:1` across `25–200 °C`).

---

## License

Released under the [MIT License](LICENSE).
