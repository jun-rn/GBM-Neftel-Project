# GBM Neftel Cell-State Scoring & Cross-Cohort Analysis Toolkit

An end-to-end single-cell RNA sequencing (scRNA-seq) bioinformatics pipeline and interactive **Streamlit** web application (`app.py`) for reproducing and validating the four **Neftel et al. (2019)** glioblastoma (GBM) cellular states—**MES** (Mesenchymal-like), **AC** (Astrocytic-like), **OPC** (Oligodendrocyte-progenitor-like), and **NPC** (Neural-progenitor-like)—across independent cohorts.

---

## 📌 Project Overview

Glioblastoma exhibits pronounced intratumoral heterogeneity driven by plasticity across four canonical transcriptional states. This project:

1. **Identifies malignant cells** using chromosomal copy number variation (CNV) inference via `infercnvpy`, anchored against normal immune/stromal reference populations (macrophages, T cells, oligodendrocytes).
2. **Scores individual cells** against the published Neftel et al. Table S2 gene signatures (`MES`, `AC`, `OPC`, `NPC`) using `scanpy`.
3. **Evaluates cross-cohort reproducibility** by applying the workflow to a primary dataset (**GSE131928**) and an independent validation cohort (**GSE103224**).
4. **Runs a patient-level ML batch-effect diagnostic** (5-fold stratified cross-validated Logistic Regression and Random Forest with permutation feature importance) to quantify technical platform/cohort shifts versus preserved biology.
5. **Packages the workflow into an interactive web app** (`app.py`) so users can score new raw expression matrices or explore pre-scored cohorts directly in the browser.

---

## 📂 Repository Structure

```text
GBM-Neftel-Project/
├── app.py                              # Interactive Streamlit toolkit
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes oversized raw matrices & cache
├── .streamlit/                         # Optional Streamlit theme config
├── data/                               # Reference lookup files (auto-loaded by app.py)
│   ├── neftel_signatures_TableS2.csv   # Neftel et al. (2019) state gene signatures
│   └── human_gene_positions_biomart.csv# GRCh38 gene coordinates for infercnvpy
├── scripts/                            # Analysis scripts used for dataset processing
└── results/
    ├── figures/
    │   ├── original_gse131928/         # Plots from the primary cohort
    │   ├── independent_gse103224/      # Plots from the independent validation cohort
    │   └── ml_batch_check/             # ROC curve & feature importance plots
    └── tables/
        ├── original_gse131928/         # Summary CSVs (primary cohort)
        ├── independent_gse103224/      # Summary CSVs (independent cohort)
        └── ml_batch_check/             # ML metrics & permutation importance tables
