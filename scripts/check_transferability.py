import os
import re
import glob
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import infercnvpy as cnv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------- USER SETTINGS --------------------------
# Directly scans Downloads for GSM275847*_PJ0*.filtered.matrix files
gse103224_dir = r"C:\Users\hiror\Downloads"
sig_file      = r"C:\Users\hiror\Downloads\neftel_signatures_TableS2.csv"
neftel_res    = r"C:\Users\hiror\OneDrive\Desktop\Minor Project JMI\GBM RESULT\malignant_cells_only.csv"
pos_cache     = r"C:\Users\hiror\OneDrive\Desktop\Minor Project JMI\GBM RESULT\human_gene_positions_biomart.csv"
out_dir       = r"C:\Users\hiror\OneDrive\Desktop\Minor Project JMI\GBM RESULT\Transferability_GSE103224"

os.makedirs(out_dir, exist_ok=True)

# Exclude IDH1-R132H mutant patient PJ016
EXCLUDE_PATIENTS = {"PJ016"}

# Filtering thresholds (same as run_infercnvpy.py)
min_cells_per_patient = 30
cnv_signal_thresh     = 0.01
cnv_corr_thresh       = 0.20

normal_markers = {
    "Macrophage":      ["CD14", "CD68", "C1QA", "C1QB", "AIF1", "CSF1R", "TYROBP", "FCER1G"],
    "T_cell":          ["CD3D", "CD3E", "CD2", "TRAC", "LCK", "IL7R", "CD8A"],
    "Oligodendrocyte": ["MOG", "MBP", "PLP1", "CLDN11", "MAG", "OPALIN"],
}

# ---------------------------- 1. LOAD SIGNATURES ---------------------
sigs_df = pd.read_csv(sig_file)
state_genes = {"MES": [], "AC": [], "OPC": [], "NPC": []}
for mod, grp in sigs_df.groupby("module"):
    m_up = str(mod).upper()
    genes = grp["gene"].dropna().astype(str).str.strip().tolist()
    if "MES" in m_up:
        state_genes["MES"].extend(genes)
    elif "AC" in m_up:
        state_genes["AC"].extend(genes)
    elif "OPC" in m_up:
        state_genes["OPC"].extend(genes)
    elif "NPC" in m_up:
        state_genes["NPC"].extend(genes)

for k in state_genes:
    state_genes[k] = sorted(list(set(state_genes[k])))

states = ["MES", "AC", "OPC", "NPC"]

# ---------------------------- 2. LOAD CACHED BIOMART -----------------
gp = pd.read_csv(pos_cache, index_col=0)
gp = gp[~gp.index.duplicated(keep="first")]

def attach_gene_positions(adata):
    adata.var["chromosome"] = gp.reindex(adata.var_names)["chromosome"].values
    adata.var["start"]      = gp.reindex(adata.var_names)["start"].values
    adata.var["end"]        = gp.reindex(adata.var_names)["end"].values
    return adata

# ---------------------------- 3. FIND PATIENT FILES ------------------
all_files = sorted(glob.glob(os.path.join(gse103224_dir, "GSE103224_RAW", "*", "*.filtered.matrix.txt")))
matrix_files = [f for f in all_files if os.path.isfile(f)]
print(f"Found {len(matrix_files)} PJ0* matrix files:")
for mf in matrix_files:
    print("  -", mf)

def extract_patient_id(filepath):
    m = re.search(r"(PJ\d+)", os.path.basename(filepath), re.IGNORECASE)
    return m.group(1).upper() if m else os.path.basename(filepath)

# ---------------------------- 4. PROCESS EACH PATIENT ----------------
def run_patient(path, patient_id):
    print(f"\n=== Processing {patient_id} ({os.path.basename(path)}) ===")
    # Headerless tab-separated matrix: col 0 = Ensembl ID, col 1 = Gene Symbol, cols 2+ = counts
    df = pd.read_csv(path, sep="\t", header=None, low_memory=False)
    gene_symbols = df.iloc[:, 1].astype(str).str.strip().values
    counts = df.iloc[:, 2:].to_numpy(dtype=np.float32)

    adata = sc.AnnData(counts.T.copy())
    adata.var_names = gene_symbols
    adata.var_names_make_unique()
    adata.obs_names = [f"{patient_id}_cell{i}" for i in range(adata.n_obs)]
    adata.obs["patient"]    = patient_id
    adata.obs["cohort"]     = "GSE103224"
    adata.obs["technology"] = "GSE103224"

    # Basic QC
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    print(f"  After QC (cells x genes): {adata.shape}")

    # Normalize raw UMI counts -> log1p(CPM/10k)
    sc.pp.normalize_total(adata, target_sum=1e4)
    adata.X = np.array(adata.X, dtype=np.float32, copy=True)
    sc.pp.log1p(adata)

    # Identify reference non-malignant cells using normal markers
    for label, g_list in normal_markers.items():
        present = [g for g in g_list if g in adata.var_names]
        if len(present) >= 2:
            sc.tl.score_genes(adata, gene_list=present, score_name=f"norm_{label}")
        else:
            adata.obs[f"norm_{label}"] = 0.0

    norm_cols = [f"norm_{k}" for k in normal_markers]
    adata.obs["max_norm_score"]   = adata.obs[norm_cols].max(axis=1)
    adata.obs["best_norm_type"]   = adata.obs[norm_cols].idxmax(axis=1).str.replace("norm_", "")
    thresh = max(0.5, adata.obs["max_norm_score"].quantile(0.90))
    adata.obs["is_normal_marker"] = adata.obs["max_norm_score"] >= thresh
    adata.obs["ref_group"]        = np.where(adata.obs["is_normal_marker"], adata.obs["best_norm_type"], "Unknown")
    ref_cats = [c for c in adata.obs["ref_group"].unique() if c != "Unknown"]
    print(f"  Reference cells: {int(adata.obs['is_normal_marker'].sum())} across {ref_cats}")

    # Attach cached BioMart genomic coordinates & run infercnvpy
    adata = attach_gene_positions(adata)
    if len(ref_cats) > 0:
        cnv.tl.infercnv(
            adata,
            reference_key="ref_group",
            reference_cat=ref_cats,
            window_size=100,
            min_mean=0.1,
        )
        cnv_mat = adata.obsm["X_cnv"]
        cnv_dense = cnv_mat.toarray() if hasattr(cnv_mat, "toarray") else np.asarray(cnv_mat)
        cna_signal = np.nanmean(cnv_dense ** 2, axis=1)
        top_k = max(10, int(0.05 * len(cna_signal)))
        top_idx = np.argsort(cna_signal)[-top_k:]
        ref_profile = np.nanmean(cnv_dense[top_idx, :], axis=0)
        cna_corr = np.zeros(len(cna_signal))
        for i in range(cnv_dense.shape[0]):
            row = cnv_dense[i, :]
            if np.std(row) > 0 and np.std(ref_profile) > 0:
                cna_corr[i] = np.corrcoef(row, ref_profile)[0, 1]
        adata.obs["cna_signal"]   = cna_signal
        adata.obs["cna_corr"]     = cna_corr
        adata.obs["is_malignant"] = (~adata.obs["is_normal_marker"]) & (
            (adata.obs["cna_signal"] >= cnv_signal_thresh) | (adata.obs["cna_corr"] >= cnv_corr_thresh)
        )
    else:
        print(f"  WARNING: No reference normal cells found in {patient_id}, keeping all non-marker cells.")
        adata.obs["cna_signal"]   = np.nan
        adata.obs["cna_corr"]     = np.nan
        adata.obs["is_malignant"] = ~adata.obs["is_normal_marker"]

    # Score Neftel 4 states (MES, AC, OPC, NPC)
    for st in states:
        present = [g for g in state_genes[st] if g in adata.var_names]
        if len(present) >= 2:
            sc.tl.score_genes(adata, gene_list=present, score_name=st)
        else:
            adata.obs[st] = 0.0

    adata.obs["dominant_state"] = adata.obs[states].idxmax(axis=1)
    adata.obs["butterfly_x"]    = np.maximum(adata.obs["NPC"], adata.obs["OPC"]) - np.maximum(adata.obs["AC"], adata.obs["MES"])
    adata.obs["butterfly_y"]    = np.maximum(adata.obs["NPC"], adata.obs["MES"]) - np.maximum(adata.obs["OPC"], adata.obs["AC"])

    print(f"  Malignant cells kept: {int(adata.obs['is_malignant'].sum())} / {adata.n_obs}")
    return adata.obs.copy()

obs_list = []
for f in matrix_files:
    pid = extract_patient_id(f)
    if pid in EXCLUDE_PATIENTS:
        print(f"\n[SKIPPED] {pid} (IDH1-R132H mutant excluded to match IDH-wildtype reference cohort)")
        continue
    obs_list.append(run_patient(f, pid))

gse103_all = pd.concat(obs_list, axis=0)
gse103_all.to_csv(os.path.join(out_dir, "gse103224_all_cells_with_cnv.csv"))

gse103_mal = gse103_all[gse103_all["is_malignant"]].copy()
gse103_mal.to_csv(os.path.join(out_dir, "gse103224_malignant_cells_only.csv"))
print(f"\nTotal GSE103224 (IDH-WT) cells: {len(gse103_all)} | Malignant kept: {len(gse103_mal)}")

# ---------------------------- 5. COMPARE WITH GSE131928 --------------
neftel_mal = pd.read_csv(neftel_res, index_col=0)
neftel_mal["cohort"] = "GSE131928 (" + neftel_mal["technology"].astype(str) + ")"
gse103_mal["cohort"] = "GSE103224 (IDH-WT)"

cols_keep = ["patient", "cohort", "dominant_state", "butterfly_x", "butterfly_y"] + states
combined = pd.concat([neftel_mal[cols_keep], gse103_mal[cols_keep]], axis=0, ignore_index=True)

summary = combined.groupby("cohort").agg(
    malignant_cells=("patient", "size"),
    patients=("patient", "nunique"),
    mean_MES=("MES", "mean"),
    mean_AC=("AC", "mean"),
    mean_OPC=("OPC", "mean"),
    mean_NPC=("NPC", "mean"),
).round(4)
summary.to_csv(os.path.join(out_dir, "transferability_cohort_summary.csv"))
print("\n=== Transferability Cohort Summary ===\n", summary)

# ---------------------------- 6. TRANSFERABILITY PLOTS (T1-T4) -------
sns.set_style("whitegrid")
state_palette = {"MES": "#E41A1C", "AC": "#377EB8", "OPC": "#4DAF4A", "NPC": "#984EA3"}
cohort_order = ["GSE131928 (Smart-seq2)", "GSE131928 (10X)", "GSE103224 (IDH-WT)"]
cohort_order = [c for c in cohort_order if c in combined["cohort"].unique()]

# Plot T1: Dominant State Proportions (3-way comparison)
prop = combined.groupby(["cohort", "dominant_state"]).size().reset_index(name="n")
prop["pct"] = 100 * prop["n"] / prop.groupby("cohort")["n"].transform("sum")
plt.figure(figsize=(9, 5.5), facecolor="white")
sns.barplot(data=prop, x="cohort", y="pct", hue="dominant_state",
            order=cohort_order, hue_order=states, palette=state_palette)
plt.ylabel("% of Malignant Cells")
plt.xlabel("")
plt.title("Neftel State Composition: GSE131928 vs GSE103224 (IDH-WT)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T1_state_proportions_comparison.png"), dpi=200, facecolor="white")
plt.close()

# Plot T2: Continuous Score Distributions (Box comparison)
comp_long = combined.melt(id_vars=["cohort"], value_vars=states, var_name="state", value_name="score")
plt.figure(figsize=(10, 5.5), facecolor="white")
sns.boxplot(data=comp_long, x="state", y="score", hue="cohort",
            order=states, hue_order=cohort_order, showfliers=False, palette="Set2")
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.ylabel("Module Score (log-normalized)")
plt.xlabel("Neftel Cellular State")
plt.title("Transferability of Continuous State Scores Across Cohorts")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T2_score_distributions_comparison.png"), dpi=200, facecolor="white")
plt.close()

# Plot T3: GSE103224 Butterfly Plot
plt.figure(figsize=(6.5, 5.5), facecolor="white")
sns.scatterplot(
    data=gse103_mal, x="butterfly_x", y="butterfly_y",
    hue="dominant_state", hue_order=states, palette=state_palette,
    alpha=0.45, s=12
)
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.title(f"GSE103224 (IDH-WT) Neftel 2D Butterfly Plot (n={len(gse103_mal)})")
plt.xlabel("max(NPC, OPC) - max(AC, MES)")
plt.ylabel("max(NPC, MES) - max(OPC, AC)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T3_gse103224_butterfly.png"), dpi=200, facecolor="white")
plt.close()

# Plot T4: Pairwise State Correlation Comparison (all 3 cohorts side-by-side)
fig, axes = plt.subplots(1, len(cohort_order), figsize=(5 * len(cohort_order), 4.5), facecolor="white")
if len(cohort_order) == 1:
    axes = [axes]
for ax, coh in zip(axes, cohort_order):
    corr_mat = combined[combined["cohort"] == coh][states].corr()
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, ax=ax)
    ax.set_title(coh)
plt.suptitle("Pairwise State Score Correlations Across Cohorts")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T4_state_correlations_comparison.png"), dpi=200, facecolor="white")
plt.close()

# ---------------------------- 7. EXTRA TRANSFERABILITY PLOTS (T5-T8) -
# Plot T5: Per-patient state composition in GSE103224 (mirrors Fig 6)
gse_pt_prop = gse103_mal.groupby(["patient", "dominant_state"]).size().unstack(fill_value=0)
for st in states:
    if st not in gse_pt_prop.columns:
        gse_pt_prop[st] = 0
gse_pt_prop = gse_pt_prop[states]
gse_pt_pct = gse_pt_prop.div(gse_pt_prop.sum(axis=1), axis=0) * 100

ax = gse_pt_pct.plot(
    kind="barh", stacked=True, figsize=(8.5, max(4.5, 0.5 * len(gse_pt_pct))),
    color=[state_palette[s] for s in states], width=0.75
)
ax.figure.set_facecolor("white")
plt.xlabel("% of Malignant Cells")
plt.ylabel("Patient (GSE103224 IDH-WT)")
plt.title("Per-Patient Malignant State Composition (GSE103224)")
plt.legend(title="State", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T5_gse103224_patient_composition.png"), dpi=200, facecolor="white")
plt.close()

# Plot T6: Combined patient-level mean score heatmap (both cohorts together)
pt_counts = combined.groupby(["patient", "cohort"]).size().reset_index(name="n")
keep_pts = pt_counts[pt_counts["n"] >= min_cells_per_patient][["patient", "cohort"]]
comb_pt = combined.merge(keep_pts, on=["patient", "cohort"], how="inner")

hm_df = comb_pt.groupby(["cohort", "patient"])[states].mean().reset_index()
hm_df["label"] = hm_df["patient"] + "  [" + hm_df["cohort"] + "]"
hm_mat = hm_df.set_index("label")[states]

plt.figure(figsize=(7.5, max(6, 0.28 * len(hm_mat))), facecolor="white")
sns.heatmap(hm_mat, cmap="RdBu_r", center=0, linewidths=0.2)
plt.title("Patient-Level Mean Neftel State Scores (All Cohorts Combined)")
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T6_patient_mean_heatmap_combined.png"), dpi=200, facecolor="white")
plt.close()

# Plot T7: Z-scored state distributions (removes platform scale shift)
comb_z = combined.copy()
for coh in cohort_order:
    mask = comb_z["cohort"] == coh
    for s in states:
        mu, sd = comb_z.loc[mask, s].mean(), comb_z.loc[mask, s].std()
        comb_z.loc[mask, s] = (comb_z.loc[mask, s] - mu) / (sd if sd > 0 else 1.0)

z_long = comb_z.melt(id_vars=["cohort"], value_vars=states, var_name="state", value_name="z_score")
plt.figure(figsize=(10, 5.5), facecolor="white")
sns.violinplot(
    data=z_long, x="state", y="z_score", hue="cohort",
    order=states, hue_order=cohort_order, inner="quartile", palette="Set2"
)
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.ylabel("Within-Cohort Z-Scored State Score")
plt.xlabel("Neftel Cellular State")
plt.title("Standardized Neftel State Profiles Across Cohorts")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T7_signature_score_shift_zscore.png"), dpi=200, facecolor="white")
plt.close()

# Plot T8: Patient-level Shannon Diversity Index across cohorts
div_rows = []
for (pt, coh), g in comb_pt.groupby(["patient", "cohort"]):
    ps = np.array([(g["dominant_state"] == s).mean() for s in states])
    ps = ps[ps > 0]
    h = float(-np.sum(ps * np.log(ps)))
    div_rows.append({"patient": pt, "cohort": coh, "shannon_diversity": h})

div_df = pd.DataFrame(div_rows)
div_df.to_csv(os.path.join(out_dir, "patient_shannon_diversity_all_cohorts.csv"), index=False)

plt.figure(figsize=(8, 5), facecolor="white")
sns.boxplot(data=div_df, x="cohort", y="shannon_diversity", order=cohort_order, palette="Set2", showfliers=False)
sns.stripplot(data=div_df, x="cohort", y="shannon_diversity", order=cohort_order, color="black", alpha=0.65, size=6)
plt.ylabel("Shannon Diversity Index (H)")
plt.xlabel("")
plt.title("Intratumoral State Heterogeneity Across Cohorts (Patient Level)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "T8_shannon_diversity_comparison.png"), dpi=200, facecolor="white")
plt.close()

print(f"\nDONE! Transferability tables & all 8 comparison plots (T1-T8) saved to:\n{out_dir}")