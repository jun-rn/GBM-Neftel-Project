import io
import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import roc_curve, auc
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ---------------------------- PAGE CONFIG ----------------------------
st.set_page_config(
    page_title="GBM Neftel Cell-State Toolkit",
    page_icon="🧠",
    layout="wide",
)

# Light, clean styling override
st.markdown(
    """
    <style>
        .stApp { background-color: #FFFFFF; color: #1F2937; }
        [data-testid="stSidebar"] { background-color: #F4F7FA; }
        .stMetric { background-color: #F8FAFC; padding: 12px; border-radius: 8px; border: 1px solid #E2E8F0; }
    </style>
    """,
    unsafe_allow_html=True,
)

STATES = ["MES", "AC", "OPC", "NPC"]
STATE_PALETTE = {"MES": "#E41A1C", "AC": "#377EB8", "OPC": "#4DAF4A", "NPC": "#984EA3"}

# Portable relative paths (expects a `data/` folder right next to app.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SIG_PATH = os.path.join(BASE_DIR, "data", "neftel_signatures_TableS2.csv")
DEFAULT_POS_CACHE = os.path.join(BASE_DIR, "data", "human_gene_positions_biomart.csv")

NORMAL_MARKERS = {
    "Macrophage":      ["CD14", "CD68", "C1QA", "C1QB", "AIF1", "CSF1R", "TYROBP", "FCER1G"],
    "T_cell":          ["CD3D", "CD3E", "CD2", "TRAC", "LCK", "IL7R", "CD8A"],
    "Oligodendrocyte": ["MOG", "MBP", "PLP1", "CLDN11", "MAG", "OPALIN"],
}

st.title("GBM Neftel Cell-State Scoring & Analysis Toolkit")
st.caption(
    "Lightweight interactive tool for single-cell Neftel state scoring (MES, AC, OPC, NPC), "
    "optional infercnvpy CNV filtering, patient-level heterogeneity profiling, and interpretable ML."
)

# ---------------------------- HELPER FUNCTIONS -----------------------
def load_neftel_signatures(sig_source):
    sigs_df = pd.read_csv(sig_source)
    state_genes = {s: [] for s in STATES}
    for mod, grp in sigs_df.groupby("module"):
        m_up = str(mod).upper()
        genes = grp["gene"].dropna().astype(str).str.strip().tolist()
        for s in STATES:
            if s in m_up:
                state_genes[s].extend(genes)
    for s in STATES:
        state_genes[s] = sorted(list(set(state_genes[s])))
    return state_genes

def compute_patient_features(df, min_cells=30):
    group_cols = ["patient"]
    if "cohort" in df.columns:
        group_cols.append("cohort")
    if "dataset" in df.columns:
        group_cols.append("dataset")

    rows = []
    for keys, g in df.groupby(group_cols):
        if len(g) < min_cells:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_cells"] = len(g)
        props = []
        for s in STATES:
            row[f"mean_{s}"] = g[s].mean()
            row[f"std_{s}"] = g[s].std()
            p = (g["dominant_state"] == s).mean()
            row[f"pct_{s}"] = p
            props.append(p)
        props = np.array([p for p in props if p > 0])
        row["shannon_diversity"] = float(-np.sum(props * np.log(props)))
        rows.append(row)
    return pd.DataFrame(rows)

def render_visualizations(cells_df, pt_df):
    sns.set_style("whitegrid")
    has_cohort = "cohort" in cells_df.columns and cells_df["cohort"].nunique() > 1

    tab1, tab2, tab3, tab4 = st.tabs([
        "2D Butterfly Plot",
        "State Composition",
        "Pairwise Correlations",
        "Z-Scores & Diversity",
    ])

    with tab1:
        col_f1, _ = st.columns([1, 2])
        with col_f1:
            if has_cohort:
                chosen = st.selectbox(
                    "Filter cohort for Butterfly Plot",
                    ["All"] + sorted(cells_df["cohort"].unique().tolist()),
                )
                plot_df = cells_df if chosen == "All" else cells_df[cells_df["cohort"] == chosen]
            else:
                plot_df = cells_df

        if len(plot_df) > 10000:
            plot_df = plot_df.sample(10000, random_state=42)

        fig, ax = plt.subplots(figsize=(6.5, 5.2), facecolor="white")
        sns.scatterplot(
            data=plot_df, x="butterfly_x", y="butterfly_y",
            hue="dominant_state", hue_order=STATES, palette=STATE_PALETTE,
            alpha=0.45, s=12, ax=ax
        )
        ax.axhline(0, color="gray", linestyle="--", lw=0.8)
        ax.axvline(0, color="gray", linestyle="--", lw=0.8)
        ax.set_xlabel("max(NPC, OPC) - max(AC, MES)")
        ax.set_ylabel("max(NPC, MES) - max(OPC, AC)")
        ax.set_title(f"Neftel 2D Butterfly Plot (n={len(plot_df)} cells)")
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            if has_cohort:
                prop = cells_df.groupby(["cohort", "dominant_state"]).size().reset_index(name="n")
                prop["pct"] = 100 * prop["n"] / prop.groupby("cohort")["n"].transform("sum")
                fig, ax = plt.subplots(figsize=(6.5, 4.8), facecolor="white")
                sns.barplot(
                    data=prop, x="cohort", y="pct", hue="dominant_state",
                    hue_order=STATES, palette=STATE_PALETTE, ax=ax
                )
                ax.set_ylabel("% of Cells")
                ax.set_xlabel("")
                ax.set_title("Dominant State Composition by Cohort")
                plt.xticks(rotation=15)
                st.pyplot(fig)
                plt.close(fig)
            else:
                prop = cells_df["dominant_state"].value_counts(normalize=True).reindex(STATES, fill_value=0) * 100
                fig, ax = plt.subplots(figsize=(5.5, 4.2), facecolor="white")
                ax.bar(prop.index, prop.values, color=[STATE_PALETTE[s] for s in STATES])
                ax.set_ylabel("% of Cells")
                ax.set_title("Dominant State Proportions")
                st.pyplot(fig)
                plt.close(fig)

        with c2:
            pt_counts = cells_df.groupby(["patient", "dominant_state"]).size().unstack(fill_value=0)
            for s in STATES:
                if s not in pt_counts.columns:
                    pt_counts[s] = 0
            pt_pct = pt_counts[STATES].div(pt_counts[STATES].sum(axis=1), axis=0) * 100
            if len(pt_pct) > 25:
                pt_pct = pt_pct.head(25)
            fig, ax = plt.subplots(figsize=(6.5, max(4.2, 0.25 * len(pt_pct))), facecolor="white")
            pt_pct.plot(kind="barh", stacked=True, color=[STATE_PALETTE[s] for s in STATES], width=0.75, ax=ax)
            ax.set_xlabel("% of Cells")
            ax.set_ylabel("Patient")
            ax.set_title("Per-Patient State Composition")
            ax.legend(title="State", bbox_to_anchor=(1.02, 1), loc="upper left")
            st.pyplot(fig)
            plt.close(fig)

    with tab3:
        if has_cohort:
            cohorts = sorted(cells_df["cohort"].unique().tolist())
            fig, axes = plt.subplots(1, len(cohorts), figsize=(4.8 * len(cohorts), 4.2), facecolor="white")
            if len(cohorts) == 1:
                axes = [axes]
            for ax, coh in zip(axes, cohorts):
                corr = cells_df[cells_df["cohort"] == coh][STATES].corr()
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, ax=ax)
                ax.set_title(coh)
            st.pyplot(fig)
            plt.close(fig)
        else:
            fig, ax = plt.subplots(figsize=(5.5, 4.5), facecolor="white")
            corr = cells_df[STATES].corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0, square=True, ax=ax)
            ax.set_title("Pairwise State Score Correlations")
            st.pyplot(fig)
            plt.close(fig)

    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            z_df = cells_df.copy()
            if has_cohort:
                for coh in z_df["cohort"].unique():
                    mask = z_df["cohort"] == coh
                    for s in STATES:
                        sd = z_df.loc[mask, s].std()
                        z_df.loc[mask, s] = (z_df.loc[mask, s] - z_df.loc[mask, s].mean()) / (sd if sd > 0 else 1.0)
                z_long = z_df.melt(id_vars=["cohort"], value_vars=STATES, var_name="state", value_name="z_score")
                fig, ax = plt.subplots(figsize=(6.5, 4.6), facecolor="white")
                sns.violinplot(data=z_long, x="state", y="z_score", hue="cohort", order=STATES, inner="quartile", palette="Set2", ax=ax)
            else:
                for s in STATES:
                    sd = z_df[s].std()
                    z_df[s] = (z_df[s] - z_df[s].mean()) / (sd if sd > 0 else 1.0)
                z_long = z_df.melt(value_vars=STATES, var_name="state", value_name="z_score")
                fig, ax = plt.subplots(figsize=(6.0, 4.6), facecolor="white")
                sns.violinplot(data=z_long, x="state", y="z_score", order=STATES, inner="quartile", palette=STATE_PALETTE, ax=ax)
            ax.axhline(0, color="gray", linestyle="--", lw=0.8)
            ax.set_ylabel("Within-Cohort Z-Score")
            ax.set_title("Standardized Neftel State Distributions")
            st.pyplot(fig)
            plt.close(fig)

        with c2:
            if not pt_df.empty and "shannon_diversity" in pt_df.columns:
                fig, ax = plt.subplots(figsize=(6.0, 4.6), facecolor="white")
                if "cohort" in pt_df.columns and pt_df["cohort"].nunique() > 1:
                    sns.boxplot(data=pt_df, x="cohort", y="shannon_diversity", palette="Set2", showfliers=False, ax=ax)
                    sns.stripplot(data=pt_df, x="cohort", y="shannon_diversity", color="black", alpha=0.65, size=6, ax=ax)
                    plt.xticks(rotation=15)
                else:
                    sns.boxplot(y=pt_df["shannon_diversity"], color="#8DA0CB", showfliers=False, ax=ax)
                    sns.stripplot(y=pt_df["shannon_diversity"], color="black", alpha=0.7, size=7, ax=ax)
                ax.set_ylabel("Shannon Diversity Index (H)")
                ax.set_title("Patient-Level Intratumoral Heterogeneity")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Not enough patients meeting the minimum cell filter to plot Shannon diversity.")

def render_optional_ml(pt_df):
    st.subheader("Optional Interpretable ML Panel (Patient-Level)")
    if len(pt_df) < 10:
        st.info("Upload a multi-patient table (at least ~10 patients) with a binary label column to enable cross-validated ML.")
        return

    feature_cols = (
        [f"mean_{s}" for s in STATES]
        + [f"std_{s}" for s in STATES]
        + [f"pct_{s}" for s in STATES]
        + ["shannon_diversity"]
    )
    candidate_targets = [
        c for c in pt_df.columns
        if c not in feature_cols + ["patient", "n_cells"] and pt_df[c].nunique() == 2
    ]

    if not candidate_targets:
        st.info("No binary label column found (e.g., `dataset`, `cohort`, or a custom metadata column). Skipping ML.")
        return

    target_col = st.selectbox("Select binary target column", candidate_targets)
    if st.button("Run 5-Fold Cross-Validated ML"):
        classes = sorted(pt_df[target_col].dropna().unique().tolist())
        pos_class = classes[1]
        y = (pt_df[target_col] == pos_class).astype(int).values
        X = pt_df[feature_cols].fillna(0)
        n_splits = min(5, int(y.sum()), int((1 - y).sum()))
        if n_splits < 2:
            st.warning("Not enough samples in one of the classes for cross-validation.")
            return

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        models = {
            "LogisticRegression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, class_weight="balanced", random_state=42)),
            ]),
            "RandomForest": RandomForestClassifier(
                n_estimators=200, max_depth=3, class_weight="balanced", random_state=42
            ),
        }

        metrics = []
        imp_dict = {}
        fig_roc, ax_roc = plt.subplots(figsize=(5.5, 4.5), facecolor="white")

        for name, model in models.items():
            res = cross_validate(model, X, y, cv=cv, scoring=["balanced_accuracy", "roc_auc"])
            metrics.append({
                "Model": name,
                "Balanced Acc": f"{res['test_balanced_accuracy'].mean():.3f} ± {res['test_balanced_accuracy'].std():.3f}",
                "ROC-AUC": f"{res['test_roc_auc'].mean():.3f} ± {res['test_roc_auc'].std():.3f}",
            })
            y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            fpr, tpr, _ = roc_curve(y, y_prob)
            ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (OOF AUC = {auc(fpr, tpr):.2f})")

            model.fit(X, y)
            perm = permutation_importance(model, X, y, n_repeats=30, random_state=42, scoring="roc_auc")
            imp_dict[name] = pd.Series(perm.importances_mean, index=feature_cols)

        st.dataframe(pd.DataFrame(metrics), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title(f"ROC Curve: {pos_class} vs {classes[0]}")
            ax_roc.legend(loc="lower right")
            st.pyplot(fig_roc)
            plt.close(fig_roc)

        with c2:
            imp_df = pd.DataFrame(imp_dict).sort_values("RandomForest", ascending=True)
            fig_imp, ax_imp = plt.subplots(figsize=(6.5, 4.8), facecolor="white")
            imp_df.plot(kind="barh", ax=ax_imp, width=0.75)
            ax_imp.axvline(0, color="gray", linestyle="--", lw=0.8)
            ax_imp.set_xlabel("Mean Permutation Importance (AUC drop)")
            ax_imp.set_title("Feature Importance")
            st.pyplot(fig_imp)
            plt.close(fig_imp)

# ---------------------------- SIDEBAR MODE ---------------------------
mode = st.sidebar.radio(
    "Choose Input Mode",
    ["Raw Expression Matrix (.tsv / .txt / .csv)", "Pre-Scored Malignant-Cell CSV(s)"],
)
min_cells = st.sidebar.number_input("Min cells per patient (summary/ML)", min_value=5, max_value=200, value=30, step=5)

# ---------------------------- MODE 1: RAW MATRIX ---------------------
if mode == "Raw Expression Matrix (.tsv / .txt / .csv)":
    st.subheader("1. Upload Raw Expression Matrix")
    sig_file = st.file_uploader("Neftel Signatures CSV (optional if included in `data/`)", type=["csv"])
    raw_file = st.file_uploader("Expression Matrix (.tsv, .txt, .csv)", type=["tsv", "txt", "csv"])

    if raw_file is not None:
        raw_bytes = raw_file.getvalue()
        c_opt1, c_opt2, c_opt3 = st.columns(3)
        with c_opt1:
            sep_choice = st.selectbox("Delimiter", ["Tab (\\t)", "Comma (,)"])
            sep = "\t" if "Tab" in sep_choice else ","
        with c_opt2:
            has_header = st.checkbox("File has header row", value=True)
            transpose = st.checkbox("Transpose (genes as columns)", value=False)
        with c_opt3:
            norm_type = st.selectbox(
                "Data type",
                ["Raw UMI counts (normalize_total + log1p)", "Already log-normalized / TPM"],
            )

        preview_df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, header=0 if has_header else None, nrows=5)
        st.write("**File Preview (first 5 rows, first 6 columns):**")
        st.dataframe(preview_df.iloc[:, :min(6, preview_df.shape[1])], use_container_width=True)

        c_col1, c_col2, c_col3 = st.columns(3)
        with c_col1:
            gene_col = st.number_input(
                "Gene Symbol column index (0-based)",
                min_value=0, max_value=max(0, preview_df.shape[1] - 1),
                value=1 if preview_df.shape[1] > 1 and not has_header else 0,
            )
        with c_col2:
            data_start_col = st.number_input(
                "First cell-count column index (0-based)",
                min_value=0, max_value=max(0, preview_df.shape[1] - 1),
                value=min(2, preview_df.shape[1] - 1),
            )
        with c_col3:
            patient_label = st.text_input("Patient / Sample ID", value=os.path.splitext(raw_file.name)[0])

        run_cnv = st.checkbox(
            "Run infercnvpy CNV filtering (slower, removes putative non-malignant cells)",
            value=False,
        )

        # Fallback uploader if running app.py standalone without the bundled `data/` file
        pos_file = None
        if run_cnv and not os.path.exists(DEFAULT_POS_CACHE):
            st.info(
                "Gene coordinate file (`human_gene_positions_biomart.csv`) not found in `data/`. "
                "Download it from [Ensembl BioMart](https://www.ensembl.org/biomart/martview) "
                "(select **Human genes (GRCh38)** → Attributes: *Gene name*, *Chromosome/scaffold name*, "
                "*Gene start (bp)*, *Gene end (bp)* → export as CSV) and upload it below."
            )
            pos_file = st.file_uploader("Upload human_gene_positions_biomart.csv", type=["csv"], key="pos_uploader")

        if st.button("Run Neftel Scoring & Analysis", type="primary"):
            sig_source = sig_file if sig_file is not None else (DEFAULT_SIG_PATH if os.path.exists(DEFAULT_SIG_PATH) else None)
            if sig_source is None:
                st.error("Please upload `neftel_signatures_TableS2.csv` (or place it in `data/`).")
                st.stop()

            state_genes = load_neftel_signatures(sig_source)
            with st.spinner("Reading matrix and scoring cells..."):
                df_full = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, header=0 if has_header else None, low_memory=False)
                if transpose:
                    genes = df_full.columns[data_start_col:].astype(str).str.strip().values
                    mat = df_full.iloc[:, data_start_col:].to_numpy(dtype=np.float32)
                    adata = sc.AnnData(mat.copy())
                else:
                    genes = df_full.iloc[:, gene_col].astype(str).str.strip().values
                    mat = df_full.iloc[:, data_start_col:].to_numpy(dtype=np.float32)
                    adata = sc.AnnData(mat.T.copy())

                adata.var_names = genes
                adata.var_names_make_unique()
                adata.obs_names = [f"{patient_label}_cell{i}" for i in range(adata.n_obs)]
                adata.obs["patient"] = patient_label

                sc.pp.filter_cells(adata, min_genes=200)
                sc.pp.filter_genes(adata, min_cells=3)

                if "Raw UMI" in norm_type:
                    sc.pp.normalize_total(adata, target_sum=1e4)
                    adata.X = np.array(adata.X, dtype=np.float32, copy=True)
                    sc.pp.log1p(adata)

                # Optional infercnvpy filtering
                cnv_note = "Skipped (lightweight mode)"
                if run_cnv:
                    pos_source = pos_file if pos_file is not None else (DEFAULT_POS_CACHE if os.path.exists(DEFAULT_POS_CACHE) else None)
                    if pos_source is None:
                        st.warning("No gene coordinate file provided. Skipping CNV filtering.")
                    else:
                        import infercnvpy as cnv
                        gp = pd.read_csv(pos_source)
                        # Normalize column names if downloaded directly from Ensembl BioMart
                        col_map = {
                            "Gene name": "gene",
                            "Chromosome/scaffold name": "chromosome",
                            "Gene start (bp)": "start",
                            "Gene end (bp)": "end",
                        }
                        if set(col_map.keys()).issubset(gp.columns):
                            gp = gp.rename(columns=col_map)
                        if "gene" in gp.columns:
                            gp = gp.dropna(subset=["gene"]).drop_duplicates(subset=["gene"]).set_index("gene")
                        else:
                            gp = gp.set_index(gp.columns[0])
                        gp = gp[~gp.index.duplicated(keep="first")]

                        adata.var["chromosome"] = gp.reindex(adata.var_names)["chromosome"].values
                        adata.var["start"] = gp.reindex(adata.var_names)["start"].values
                        adata.var["end"] = gp.reindex(adata.var_names)["end"].values

                        for label, g_list in NORMAL_MARKERS.items():
                            present = [g for g in g_list if g in adata.var_names]
                            if len(present) >= 2:
                                sc.tl.score_genes(adata, gene_list=present, score_name=f"norm_{label}")
                            else:
                                adata.obs[f"norm_{label}"] = 0.0

                        norm_cols = [f"norm_{k}" for k in NORMAL_MARKERS]
                        adata.obs["max_norm_score"] = adata.obs[norm_cols].max(axis=1)
                        adata.obs["best_norm_type"] = adata.obs[norm_cols].idxmax(axis=1).str.replace("norm_", "")
                        thresh = max(0.5, adata.obs["max_norm_score"].quantile(0.90))
                        adata.obs["is_normal_marker"] = adata.obs["max_norm_score"] >= thresh
                        adata.obs["ref_group"] = np.where(adata.obs["is_normal_marker"], adata.obs["best_norm_type"], "Unknown")
                        ref_cats = [c for c in adata.obs["ref_group"].unique() if c != "Unknown"]

                        if len(ref_cats) > 0:
                            cnv.tl.infercnv(adata, reference_key="ref_group", reference_cat=ref_cats, window_size=100, min_mean=0.1)
                            cnv_mat = adata.obsm["X_cnv"]
                            cnv_dense = cnv_mat.toarray() if hasattr(cnv_mat, "toarray") else np.asarray(cnv_mat)
                            cna_signal = np.nanmean(cnv_dense ** 2, axis=1)
                            top_k = max(10, int(0.05 * len(cna_signal)))
                            ref_profile = np.nanmean(cnv_dense[np.argsort(cna_signal)[-top_k:], :], axis=0)
                            cna_corr = np.array([
                                np.corrcoef(row, ref_profile)[0, 1] if np.std(row) > 0 and np.std(ref_profile) > 0 else 0.0
                                for row in cnv_dense
                            ])
                            is_mal = (~adata.obs["is_normal_marker"]) & ((cna_signal >= 0.01) | (cna_corr >= 0.20))
                            adata = adata[is_mal].copy()
                            cnv_note = f"Applied ({adata.n_obs} malignant kept)"
                        else:
                            cnv_note = "No reference normal cells detected"

                total_sig = sum(len(v) for v in state_genes.values())
                matched_sig = sum(len([g for g in v if g in adata.var_names]) for v in state_genes.values())

                if matched_sig < 10:
                    st.error(
                        f"Only {matched_sig} / {total_sig} Neftel signature genes matched. "
                        "Check your Gene Symbol column index, delimiter, or Transpose checkbox."
                    )
                    st.stop()

                for s in STATES:
                    present = [g for g in state_genes[s] if g in adata.var_names]
                    if len(present) >= 2:
                        sc.tl.score_genes(adata, gene_list=present, score_name=s)
                    else:
                        adata.obs[s] = 0.0

                adata.obs["dominant_state"] = adata.obs[STATES].idxmax(axis=1)
                adata.obs["butterfly_x"] = np.maximum(adata.obs["NPC"], adata.obs["OPC"]) - np.maximum(adata.obs["AC"], adata.obs["MES"])
                adata.obs["butterfly_y"] = np.maximum(adata.obs["NPC"], adata.obs["MES"]) - np.maximum(adata.obs["OPC"], adata.obs["AC"])

                # Save results in session_state so downloads don't wipe the page
                st.session_state["raw_results"] = {
                    "cells_df": adata.obs.copy(),
                    "pt_df": compute_patient_features(adata.obs.copy(), min_cells=min_cells),
                    "n_cells": adata.n_obs,
                    "n_genes": adata.n_vars,
                    "matched_sig": matched_sig,
                    "total_sig": total_sig,
                    "patient_label": patient_label,
                    "cnv_note": cnv_note,
                }

        # Display persisted results even after clicking download buttons
        if "raw_results" in st.session_state:
            r = st.session_state["raw_results"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Cells Retained", f"{r['n_cells']:,}")
            m2.metric("Genes Retained", f"{r['n_genes']:,}")
            m3.metric("Neftel Genes Matched", f"{r['matched_sig']} / {r['total_sig']}")
            m4.metric("CNV Filtering", r["cnv_note"])

            st.subheader("Patient-Level Summary & Download")
            st.dataframe(r["pt_df"], use_container_width=True)
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Cell Scores CSV",
                r["cells_df"].to_csv().encode("utf-8"),
                file_name=f"{r['patient_label']}_neftel_scores.csv",
                mime="text/csv",
                key="dl_raw_cells",
            )
            d2.download_button(
                "Download Patient Features CSV",
                r["pt_df"].to_csv(index=False).encode("utf-8"),
                file_name=f"{r['patient_label']}_patient_features.csv",
                mime="text/csv",
                key="dl_raw_pt",
            )

            render_visualizations(r["cells_df"], r["pt_df"])

# ---------------------------- MODE 2: PRE-SCORED CSVs ----------------
else:
    st.subheader("1. Upload Pre-Scored Malignant-Cell CSV(s)")
    uploaded_csvs = st.file_uploader(
        "Upload one or more CSVs (e.g., `malignant_cells_only.csv`, `gse103224_malignant_cells_only.csv`)",
        type=["csv"],
        accept_multiple_files=True,
    )

    if uploaded_csvs:
        dfs = []
        for f in uploaded_csvs:
            d = pd.read_csv(f, index_col=0)
            if "cohort" not in d.columns:
                if "technology" in d.columns:
                    d["cohort"] = "GSE131928 (" + d["technology"].astype(str) + ")"
                    d["dataset"] = "GSE131928"
                else:
                    d["cohort"] = os.path.splitext(f.name)[0]
                    d["dataset"] = os.path.splitext(f.name)[0]
            dfs.append(d)

        cells_df = pd.concat(dfs, axis=0, ignore_index=True)
        pt_df = compute_patient_features(cells_df, min_cells=min_cells)

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Cells", f"{len(cells_df):,}")
        m2.metric("Patients (≥ min cells)", f"{len(pt_df)}")
        m3.metric("Cohorts", f"{cells_df['cohort'].nunique()}")

        st.subheader("Patient-Level Feature Table")
        st.dataframe(pt_df, use_container_width=True)
        st.download_button(
            "Download Patient Features CSV",
            pt_df.to_csv(index=False).encode("utf-8"),
            file_name="patient_features_combined.csv",
            mime="text/csv",
            key="dl_pre_pt",
        )

        render_visualizations(cells_df, pt_df)
        st.divider()
        render_optional_ml(pt_df)