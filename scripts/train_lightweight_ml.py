import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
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

# ---------------------------- USER SETTINGS --------------------------
neftel_csv = r"C:\Users\hiror\OneDrive\Desktop\Minor Project JMI\GBM RESULT\malignant_cells_only.csv"
gse103_csv = r"C:\Users\hiror\OneDrive\Desktop\Minor Project JMI\GBM RESULT\Transferability_GSE103224\gse103224_malignant_cells_only.csv"
out_dir    = r"C:\Users\hiror\OneDrive\Desktop\Minor Project JMI\GBM RESULT\ML_Patient_Level"

os.makedirs(out_dir, exist_ok=True)
states = ["MES", "AC", "OPC", "NPC"]
min_cells = 30

# ---------------------------- 1. LOAD & MERGE CELLS ------------------
neftel = pd.read_csv(neftel_csv, index_col=0)
neftel["cohort"] = "GSE131928 (" + neftel["technology"].astype(str) + ")"
neftel["dataset"] = "GSE131928"

gse103 = pd.read_csv(gse103_csv, index_col=0)
gse103["cohort"] = "GSE103224 (IDH-WT)"
gse103["dataset"] = "GSE103224"

cols_keep = ["patient", "cohort", "dataset", "dominant_state"] + states
cells = pd.concat([neftel[cols_keep], gse103[cols_keep]], axis=0, ignore_index=True)

# ---------------------------- 2. PATIENT-LEVEL FEATURES --------------
rows = []
for (pt, coh, ds), g in cells.groupby(["patient", "cohort", "dataset"]):
    if len(g) < min_cells:
        continue
    row = {"patient": pt, "cohort": coh, "dataset": ds, "n_cells": len(g)}
    props = []
    for s in states:
        row[f"mean_{s}"] = g[s].mean()
        row[f"std_{s}"]  = g[s].std()
        p = (g["dominant_state"] == s).mean()
        row[f"pct_{s}"]  = p
        props.append(p)
    props = np.array([p for p in props if p > 0])
    row["shannon_diversity"] = float(-np.sum(props * np.log(props)))
    rows.append(row)

pt_df = pd.DataFrame(rows)
pt_df.to_csv(os.path.join(out_dir, "patient_features_all_cohorts.csv"), index=False)
print(f"Patient-level feature table built: {pt_df.shape[0]} patients x {pt_df.shape[1]} columns")
print(pt_df["cohort"].value_counts().to_string())

feature_cols = (
    [f"mean_{s}" for s in states]
    + [f"std_{s}" for s in states]
    + [f"pct_{s}" for s in states]
    + ["shannon_diversity"]
)

# ---------------------------- 3. DEFINE MODELS -----------------------
def get_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=3, class_weight="balanced", random_state=42
        ),
    }

# ---------------------------- 4. RUN CV EVALUATION -------------------
def evaluate_task(df_sub, y, task_name, plot_prefix):
    X = df_sub[feature_cols].fillna(0)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    n_splits = min(5, n_pos, n_neg)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    print(f"\n=== Task: {task_name} (n={len(y)}: pos={n_pos}, neg={n_neg}, {n_splits}-fold CV) ===")
    metrics_rows = []

    plt.figure(figsize=(6.5, 5.5), facecolor="white")
    imp_dict = {}

    for name, model in get_models().items():
        res = cross_validate(
            model, X, y, cv=cv,
            scoring=["balanced_accuracy", "roc_auc"],
            return_train_score=False,
        )
        ba_mean, ba_std   = res["test_balanced_accuracy"].mean(), res["test_balanced_accuracy"].std()
        auc_mean, auc_std = res["test_roc_auc"].mean(), res["test_roc_auc"].std()
        print(f"  {name:18s} | BalAcc: {ba_mean:.3f} ± {ba_std:.3f} | ROC-AUC: {auc_mean:.3f} ± {auc_std:.3f}")
        metrics_rows.append({
            "task": task_name,
            "model": name,
            "n_patients": len(y),
            "cv_folds": n_splits,
            "balanced_acc_mean": round(ba_mean, 4),
            "balanced_acc_std": round(ba_std, 4),
            "roc_auc_mean": round(auc_mean, 4),
            "roc_auc_std": round(auc_std, 4),
        })

        # Out-of-fold probabilities for honest ROC curve
        y_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        fpr, tpr, _ = roc_curve(y, y_prob)
        roc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (OOF AUC = {roc_val:.2f})")

        # Permutation importance on full table (for feature interpretability)
        model.fit(X, y)
        perm = permutation_importance(model, X, y, n_repeats=50, random_state=42, scoring="roc_auc")
        imp_dict[name] = pd.Series(perm.importances_mean, index=feature_cols)

    # Save ROC curve
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve: {task_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{plot_prefix}_roc_curves.png"), dpi=200, facecolor="white")
    plt.close()

    # Save Permutation Importance bar plot
    imp_df = pd.DataFrame(imp_dict).sort_values("RandomForest", ascending=True)
    ax = imp_df.plot(kind="barh", figsize=(8.5, 6), width=0.75)
    ax.figure.set_facecolor("white")
    plt.axvline(0, color="gray", linestyle="--", lw=0.8)
    plt.xlabel("Mean Permutation Importance (AUC drop)")
    plt.title(f"Feature Importance: {task_name}")
    plt.legend(title="Model", loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{plot_prefix}_permutation_importance.png"), dpi=200, facecolor="white")
    plt.close()

    return metrics_rows

all_metrics = []

# Task 1: Cross-cohort check (GSE103224 vs GSE131928)
y_cohort = (pt_df["dataset"] == "GSE103224").astype(int).values
all_metrics.extend(evaluate_task(pt_df, y_cohort, "GSE103224 vs GSE131928", "ML1_cohort"))

# Task 2: Within-cohort platform check (10X vs Smart-seq2 inside GSE131928)
neftel_pts = pt_df[pt_df["dataset"] == "GSE131928"].copy()
y_tech = (neftel_pts["cohort"] == "GSE131928 (10X)").astype(int).values
all_metrics.extend(evaluate_task(neftel_pts, y_tech, "10X vs Smart-seq2 (GSE131928)", "ML2_tech"))

metrics_df = pd.DataFrame(all_metrics)
metrics_df.to_csv(os.path.join(out_dir, "ml_metrics_summary.csv"), index=False)

print(f"\nDONE! ML tables and figures saved to:\n{out_dir}")