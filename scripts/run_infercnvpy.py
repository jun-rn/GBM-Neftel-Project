import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import infercnvpy as cnv
import matplotlib
matplotlib.use("Agg")  # saves plots directly without pausing to open popup windows
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------- USER SETTINGS --------------------------
smart_file = r"C:\Users\hiror\Downloads\GSE131928_RAW\GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv\GSM3828672_Smartseq2_GBM_IDHwt_processed_TPM.tsv"
tenx_file  = r"C:\Users\hiror\Downloads\GSE131928_RAW\GSM3828673_10X_GBM_IDHwt_processed_TPM.tsv\GSM3828673_10X_GBM_IDHwt_processed_TPM.tsv"
sig_file   = r"C:\Users\hiror\Downloads\neftel_signatures_TableS2.csv"
out_dir    = r"C:\Users\hiror\OneDrive\Desktop\Minor Project JMI\GBM RESULT"

os.makedirs(out_dir, exist_ok=True)

# Thresholds
min_cells_per_patient = 30
cnv_signal_thresh     = 0.01
cnv_corr_thresh       = 0.20

# Normal cell marker sets (used to identify reference non-malignant cells)
normal_markers = {
    "Macrophage":      ["CD14", "CD68", "C1QA", "C1QB", "AIF1", "CSF1R", "TYROBP", "FCER1G"],
    "T_cell":          ["CD3D", "CD3E", "CD2", "TRAC", "LCK", "IL7R", "CD8A"],
    "Oligodendrocyte": ["MOG", "MBP", "PLP1", "CLDN11", "MAG", "OPALIN"],
}

# ---------------------------- 1. LOAD SIGNATURES ---------------------
sigs_df = pd.read_csv(sig_file)
print("Signature columns found:", list(sigs_df.columns))

# Group Neftel sub-signatures into the 4 main states (MES, AC, OPC, NPC)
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

# Deduplicate
for k in state_genes:
    state_genes[k] = sorted(list(set(state_genes[k])))
    print(f"  {k}: {len(state_genes[k])} genes")

states = ["MES", "AC", "OPC", "NPC"]

# ---------------------------- 2. LOAD GENE POSITIONS -----------------
pos_cache = os.path.join(out_dir, "human_gene_positions_biomart.csv")

def attach_gene_positions(adata):
    """Attach chromosome, start, end to adata.var using HGNC gene symbols."""
    if os.path.exists(pos_cache):
        print("  Loading cached BioMart gene coordinates...")
        gp = pd.read_csv(pos_cache, index_col=0)
        gp = gp[~gp.index.duplicated(keep="first")]
    else:
        print("  Querying BioMart for genomic positions by gene symbol (takes ~15-30 seconds)...")
        bm = sc.queries.biomart_annotations(
            "hsapiens",
            ["hgnc_symbol", "chromosome_name", "start_position", "end_position"],
            use_cache=True,
        )
        bm = bm.dropna(subset=["hgnc_symbol", "chromosome_name", "start_position", "end_position"]).copy()
        bm["hgnc_symbol"] = bm["hgnc_symbol"].astype(str).str.strip()
        bm["chromosome"] = bm["chromosome_name"].astype(str)
        mask = ~bm["chromosome"].str.startswith("chr")
        bm.loc[mask, "chromosome"] = "chr" + bm.loc[mask, "chromosome"]

        valid_chrs = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
        bm = bm[bm["chromosome"].isin(valid_chrs)].copy()

        gp = (
            bm.rename(columns={"start_position": "start", "end_position": "end"})
            .drop_duplicates(subset=["hgnc_symbol"], keep="first")
            .set_index("hgnc_symbol")[["chromosome", "start", "end"]]
        )
        gp.to_csv(pos_cache)

    adata.var["chromosome"] = gp.reindex(adata.var_names)["chromosome"].values
    adata.var["start"]      = gp.reindex(adata.var_names)["start"].values
    adata.var["end"]        = gp.reindex(adata.var_names)["end"].values
    return adata

# ---------------------------- 3. PIPELINE PER TECH -------------------
def run_one(path, tech_name, min_mean=0.1):
    print(f"\n=== Loading {tech_name} ===")
    df = pd.read_csv(path, sep="\t", index_col=0)
    adata = sc.AnnData(df.T.astype(np.float32))
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    adata.obs["technology"] = tech_name
    # Fix: handle both '_' (10X) and '-' (Smart-seq2, e.g. MGH100-P5-A01 -> MGH100)
    adata.obs["patient"] = [str(c).split("_")[0].split("-")[0] for c in adata.obs_names]
    print(f"Loaded shape (cells x genes): {adata.shape}")

    # Log1p transform if values are still raw TPM (max > 50)
    # Log1p transform if values are still raw TPM (max > 50)
    if np.nanmax(adata.X) > 50:
        print(f"  Applying log1p normalization to {tech_name} (raw TPM detected)...")
        adata.X = np.array(adata.X, dtype=np.float32, copy=True)
        sc.pp.log1p(adata)

    # Score normal markers to flag non-malignant reference cells
    for label, g_list in normal_markers.items():
        present = [g for g in g_list if g in adata.var_names]
        if len(present) >= 2:
            sc.tl.score_genes(adata, gene_list=present, score_name=f"norm_{label}")
        else:
            adata.obs[f"norm_{label}"] = 0.0

    norm_cols = [f"norm_{k}" for k in normal_markers]
    adata.obs["max_norm_score"] = adata.obs[norm_cols].max(axis=1)
    adata.obs["best_norm_type"] = adata.obs[norm_cols].idxmax(axis=1).str.replace("norm_", "")
    thresh = max(0.5, adata.obs["max_norm_score"].quantile(0.90))
    adata.obs["is_normal_marker"] = adata.obs["max_norm_score"] >= thresh
    adata.obs["ref_group"] = np.where(adata.obs["is_normal_marker"], adata.obs["best_norm_type"], "Unknown")
    print("Reference cell counts:\n", adata.obs["ref_group"].value_counts())

    # Attach genomic positions for infercnvpy
    adata = attach_gene_positions(adata)
    valid_chr = adata.var["chromosome"].notna() & adata.var["start"].notna() & adata.var["end"].notna()
    print(f"Genes with coordinates: {valid_chr.sum()} / {adata.n_vars}")

    # Run infercnvpy
    print(f"=== Running infercnvpy on {tech_name} ===")
    ref_cats = [c for c in adata.obs["ref_group"].unique() if c != "Unknown"]
    cnv.tl.infercnv(
        adata,
        reference_key="ref_group",
        reference_cat=ref_cats,
        window_size=100,
        min_mean=min_mean,
    )

    # Extra Figure: Chromosome CNV heatmap (shows chr7 gain / chr10 loss, etc.)
    print(f"  Saving chromosome CNV heatmap for {tech_name}...")
    fig = cnv.pl.chromosome_heatmap(adata, groupby="ref_group", show=False)
    safe_name = tech_name.lower().replace("-", "")
    if fig is not None and hasattr(fig, "savefig"):
        fig.savefig(os.path.join(out_dir, f"5_cnv_chromosome_heatmap_{safe_name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    else:
        plt.savefig(os.path.join(out_dir, f"5_cnv_chromosome_heatmap_{safe_name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
        plt.close("all")

    # Compute cna_signal (mean squared CNV) and cna_corr (correlation to top 5% CNV cells)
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

    adata.obs["cna_signal"] = cna_signal
    adata.obs["cna_corr"]   = cna_corr
    adata.obs["is_malignant"] = (~adata.obs["is_normal_marker"]) & (
        (adata.obs["cna_signal"] >= cnv_signal_thresh) | (adata.obs["cna_corr"] >= cnv_corr_thresh)
    )

    # Score Neftel 4 states (MES, AC, OPC, NPC) on log1p-normalized data
    for st in states:
        present = [g for g in state_genes[st] if g in adata.var_names]
        if len(present) >= 2:
            sc.tl.score_genes(adata, gene_list=present, score_name=st)
        else:
            adata.obs[st] = 0.0

    # Assign dominant state
    adata.obs["dominant_state"] = adata.obs[states].idxmax(axis=1)

    # Butterfly 2D coordinates (Neftel et al. 2019 style)
    adata.obs["butterfly_x"] = np.maximum(adata.obs["NPC"], adata.obs["OPC"]) - np.maximum(adata.obs["AC"], adata.obs["MES"])
    adata.obs["butterfly_y"] = np.maximum(adata.obs["NPC"], adata.obs["MES"]) - np.maximum(adata.obs["OPC"], adata.obs["AC"])

    return adata.obs.copy()

# Run both technologies (using balanced min_mean on log1p scale)
obs_smart = run_one(smart_file, "Smart-seq2", min_mean=0.2)
obs_tenx  = run_one(tenx_file,  "10X",        min_mean=0.1)

cells_all = pd.concat([obs_smart, obs_tenx], axis=0)
cells_all.to_csv(os.path.join(out_dir, "all_cells_with_cnv.csv"))

cells = cells_all[cells_all["is_malignant"]].copy()
print(f"\nTotal cells: {len(cells_all)} | Malignant cells kept: {len(cells)}")
print(cells["technology"].value_counts())
cells.to_csv(os.path.join(out_dir, "malignant_cells_only.csv"))

# ---------------------------- 4. SUMMARY TABLES ----------------------
# Table A: Cohort summary for report
summary_rows = []
for tech in ["Smart-seq2", "10X"]:
    sub_all = cells_all[cells_all["technology"] == tech]
    sub_mal = cells[cells["technology"] == tech]
    n_pts_all = sub_mal["patient"].nunique()
    n_pts_30  = (sub_mal.groupby("patient").size() >= min_cells_per_patient).sum()
    summary_rows.append({
        "technology": tech,
        "total_cells": len(sub_all),
        "reference_normal_cells": int(sub_all["is_normal_marker"].sum()),
        "malignant_cells": len(sub_mal),
        "malignant_pct": round(100 * len(sub_mal) / max(1, len(sub_all)), 2),
        "patients_total": n_pts_all,
        f"patients_ge_{min_cells_per_patient}_cells": int(n_pts_30),
    })
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(out_dir, "report_cohort_summary.csv"), index=False)
print("\nCohort Summary:\n", summary_df.to_string(index=False))

# Table B: Patient mean state scores (>= 30 malignant cells)
counts = cells.groupby(["patient", "technology"]).size().reset_index(name="n_cells")
keep_pts = counts[counts["n_cells"] >= min_cells_per_patient][["patient", "technology"]]
cells_pt = cells.merge(keep_pts, on=["patient", "technology"], how="inner")

patient_tab = cells_pt.groupby(["patient", "technology"])[states].mean().reset_index()
patient_tab.columns = ["patient", "technology"] + [f"mean_{s}" for s in states]
patient_tab.to_csv(os.path.join(out_dir, "patient_mean_state_scores.csv"), index=False)
print(f"Patients with >= {min_cells_per_patient} malignant cells: {len(patient_tab)}")

# ---------------------------- 5. PLOTS (WHITE BG) --------------------
sns.set_style("whitegrid")
state_palette = {"MES": "#E41A1C", "AC": "#377EB8", "OPC": "#4DAF4A", "NPC": "#984EA3"}

# Plot 1: CNV signal vs correlation diagnostic scatter
plt.figure(figsize=(8, 6), facecolor="white")
sns.scatterplot(
    data=cells_all, x="cna_signal", y="cna_corr",
    hue="is_malignant", style="technology", alpha=0.4, s=12
)
plt.axvline(cnv_signal_thresh, color="red", linestyle="--", linewidth=1)
plt.axhline(cnv_corr_thresh, color="red", linestyle="--", linewidth=1)
plt.title("CNV Signal vs Correlation (Malignant Filtering)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "1_cnv_signal_vs_corr.png"), dpi=200, facecolor="white")
plt.close()

# Plot 2: 2D Butterfly plot of malignant cells
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="white")
for ax, tech in zip(axes, ["Smart-seq2", "10X"]):
    sub = cells[cells["technology"] == tech]
    sns.scatterplot(
        data=sub, x="butterfly_x", y="butterfly_y",
        hue="dominant_state", hue_order=states, palette=state_palette,
        alpha=0.5, s=12, ax=ax
    )
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(f"{tech} (n={len(sub)})")
    ax.set_xlabel("max(NPC, OPC) - max(AC, MES)")
    ax.set_ylabel("max(NPC, MES) - max(OPC, AC)")
plt.suptitle("Neftel 2D Butterfly Plot (Malignant Only)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "2_butterfly_plot.png"), dpi=200, facecolor="white")
plt.close()

# Plot 3: Mean State Score Heatmap per Patient (now includes BOTH Smart-seq2 & 10X!)
if len(patient_tab) > 0:
    hm_data = patient_tab.sort_values(["technology", "patient"]).copy()
    hm_data["label"] = hm_data["patient"] + " (" + hm_data["technology"] + ")"
    hm_mat = hm_data.set_index("label")[[f"mean_{s}" for s in states]]
    hm_mat.columns = states

    plt.figure(figsize=(7, max(6, 0.28 * len(hm_mat))), facecolor="white")
    sns.heatmap(hm_mat, cmap="RdBu_r", center=0, linewidths=0.2)
    plt.title("Mean State Score per Patient (Malignant Only, log1p)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "3_mean_score_heatmap.png"), dpi=200, facecolor="white")
    plt.close()

# Plot 4: Dominant state proportions by technology
prop = cells.groupby(["technology", "dominant_state"]).size().reset_index(name="n")
prop["pct"] = 100 * prop["n"] / prop.groupby("technology")["n"].transform("sum")

plt.figure(figsize=(7, 5), facecolor="white")
sns.barplot(data=prop, x="technology", y="pct", hue="dominant_state", hue_order=states, palette=state_palette)
plt.ylabel("% of Malignant Cells")
plt.title("Dominant State Composition (Malignant Only)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "4_state_proportions.png"), dpi=200, facecolor="white")
plt.close()

# Plot 6 (NEW): Stacked Barplot of State Composition per Patient
if len(cells_pt) > 0:
    pt_prop = cells_pt.groupby(["patient", "technology", "dominant_state"]).size().unstack(fill_value=0)
    for st in states:
        if st not in pt_prop.columns:
            pt_prop[st] = 0
    pt_prop = pt_prop[states]
    pt_pct = pt_prop.div(pt_prop.sum(axis=1), axis=0) * 100
    pt_pct.index = [f"{p} ({t})" for p, t in pt_pct.index]
    pt_pct = pt_pct.sort_index()

    ax = pt_pct.plot(
        kind="barh", stacked=True, figsize=(9, max(6, 0.28 * len(pt_pct))),
        color=[state_palette[s] for s in states], width=0.8
    )
    ax.figure.set_facecolor("white")
    plt.xlabel("% of Malignant Cells")
    plt.ylabel("Patient (Technology)")
    plt.title("Per-Patient Malignant State Composition (Intratumoral Heterogeneity)")
    plt.legend(title="State", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "6_patient_state_composition_stacked.png"), dpi=200, facecolor="white")
    plt.close()

# Plot 7 (NEW): Neftel State Score Distribution (Violin Plot: Smart-seq2 vs 10X)
cells_long = cells.melt(id_vars=["technology"], value_vars=states, var_name="state", value_name="score")
plt.figure(figsize=(9, 5.5), facecolor="white")
sns.violinplot(data=cells_long, x="state", y="score", hue="technology", split=True, inner="quartile", palette="Set2")
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.title("Distribution of Neftel State Scores (log1p, Malignant Only)")
plt.ylabel("Module Score")
plt.xlabel("Neftel Cellular State")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "7_state_score_violins.png"), dpi=200, facecolor="white")
plt.close()

# Plot 8 (NEW): State Score Correlation Heatmap (checks mutual exclusivity vs co-expression)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), facecolor="white")
for ax, tech in zip(axes, ["Smart-seq2", "10X"]):
    corr_mat = cells[cells["technology"] == tech][states].corr()
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, ax=ax)
    ax.set_title(f"{tech} State Correlation")
plt.suptitle("Pairwise Correlation of Neftel State Scores (Malignant Only)")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "8_state_score_correlations.png"), dpi=200, facecolor="white")
plt.close()

print(f"\nDONE! All CSV tables and 8 figures saved to:\n{out_dir}")
