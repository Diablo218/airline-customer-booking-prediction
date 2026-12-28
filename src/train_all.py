#!/usr/bin/env python3
"""Single-command reproducible pipeline: preprocessing -> Apriori/FP-Growth -> RF Classification -> K-Means -> Figures.

Run from repository root:
    python -m src.train_all
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.association_rules import mine_rules
from src.classification_model import train_booking_classifier
from src.clustering_model import perform_customer_clustering
from src.data_preprocessing import (
    DATA_DIR,
    LONG_HAUL_HOURS,
    clean_and_enrich_data,
    load_data,
    prepare_association_basket,
)

MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")

DEFAULT_THRESHOLDS = {"min_support": 0.08, "min_confidence": 0.35, "min_lift": 1.2}
EXPLORE_THRESHOLDS = {"min_support": 0.05, "min_confidence": 0.25, "min_lift": 1.0}

HIGHLIGHT_RULES = [
    (["DichVu_ChoNgoiUuTien"], ["DichVu_HanhLyThem", "DichVu_SuatAn"]),
    (["ChuyenBay_ChangDai", "DichVu_ChoNgoiUuTien"], ["DichVu_SuatAn"]),
    (["LuuTru_Hon7Ngay", "DichVu_ChoNgoiUuTien"], ["DichVu_SuatAn"]),
]


def _find_rule(rules_df: pd.DataFrame, ante: list[str], cons: list[str]):
    for _, row in rules_df.iterrows():
        if set(row["antecedents"]) == set(ante) and set(row["consequents"]) == set(cons):
            return {
                "antecedents": ante,
                "consequents": cons,
                "support": round(float(row["support"]), 4),
                "confidence": round(float(row["confidence"]), 4),
                "lift": round(float(row["lift"]), 4),
            }
    return None


def build_rules_summary(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    basket = prepare_association_basket(df, include_context=True)
    freq_d, rules_d = mine_rules(basket, **DEFAULT_THRESHOLDS)
    freq_e, rules_e = mine_rules(basket, **EXPLORE_THRESHOLDS)
    service_only = prepare_association_basket(df, include_context=False)
    _, rules_s = mine_rules(service_only, **DEFAULT_THRESHOLDS)
    highlights = [h for h in (_find_rule(rules_e, a, c) for a, c in HIGHLIGHT_RULES) if h]
    summary = {
        "long_haul_hours": LONG_HAUL_HOURS,
        "default_thresholds": DEFAULT_THRESHOLDS,
        "default_n_itemsets": int(len(freq_d)),
        "default_n_rules": int(len(rules_d)),
        "explore_thresholds": EXPLORE_THRESHOLDS,
        "explore_n_itemsets": int(len(freq_e)),
        "explore_n_rules": int(len(rules_e)),
        "services_only_n_rules": int(len(rules_s)),
        "highlight_rules": highlights,
    }
    return summary, rules_d


def generate_figures(df: pd.DataFrame, rules_d: pd.DataFrame, clf_res: dict, cl_res: dict) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid", font="DejaVu Sans")

    # Fig 1: Ancillary service adoption & Haul-type comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=200)
    svc_rates = {
        "Extra Baggage": df["wants_extra_baggage"].mean() * 100.0,
        "In-Flight Meals": df["wants_in_flight_meals"].mean() * 100.0,
        "Preferred Seat": df["wants_preferred_seat"].mean() * 100.0,
        "Booking Completed": df["booking_complete"].mean() * 100.0,
    }
    bars = axes[0].bar(list(svc_rates.keys()), list(svc_rates.values()), color=["#2563EB", "#0F766E", "#D97706", "#DC2626"], width=0.55)
    for b, v in zip(bars, svc_rates.values()):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontweight="bold")
    axes[0].set_ylim(0, 85)
    axes[0].set_ylabel("Share of Bookings (%)")
    axes[0].set_title(f"(A) Overall Service Uptake & Conversion (N={len(df):,})", fontweight="bold")

    haul = df.groupby("flight_haul_type", observed=False)[["wants_extra_baggage", "wants_preferred_seat", "wants_in_flight_meals"]].mean() * 100.0
    haul.columns = ["Extra Baggage", "Preferred Seat", "In-Flight Meals"]
    haul.index = ["Short (<5h)", "Mid (5–7.5h)", "Long (>=7.5h)"]
    haul.plot(kind="bar", ax=axes[1], color=["#2563EB", "#D97706", "#0F766E"], width=0.72)
    axes[1].set_ylabel("Adoption Rate (%)")
    axes[1].set_title("(B) Ancillary Adoption by Flight Haul Duration", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_service_bundles_and_haul.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 2: Association Rules scatter (Support vs Confidence colored by Lift)
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=200)
    sc = ax.scatter(
        rules_d["support"],
        rules_d["confidence"],
        c=rules_d["lift"],
        cmap="viridis",
        alpha=0.72,
        s=32,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Lift")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    ax.set_title(f"Mined Association Rules ({len(rules_d):,} rules | supp≥0.08, conf≥0.35, lift≥1.2)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_association_rules_scatter.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 3: Classifier Evaluation (Confusion Matrix, ROC/PR Curves, Feature Importance)
    m = clf_res["metrics"]
    curves = clf_res["curves"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)

    cm = np.array(m["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Incomplete", "Pred: Complete"],
        yticklabels=["Actual: Incomplete", "Actual: Complete"],
        ax=axes[0],
    )
    axes[0].set_title(f"(A) Confusion Matrix (Recall={m['recall_complete']*100:.1f}%)", fontweight="bold")

    axes[1].plot(curves["fpr"], curves["tpr"], color="#1D4ED8", lw=2.2, label=f"ROC (AUC = {m['roc_auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], color="#94A3B8", ls="--", lw=1.3, label="Random Baseline")
    axes[1].plot(curves["recall"], curves["precision"], color="#059669", lw=2.0, label=f"PR (AP = {m['pr_auc']:.3f})")
    axes[1].set_xlabel("FPR (ROC) / Recall (PR)")
    axes[1].set_ylabel("TPR (ROC) / Precision (PR)")
    axes[1].set_title("(B) ROC & Precision-Recall Curves", fontweight="bold")
    axes[1].legend(fontsize=8.5, loc="lower left")

    fi = clf_res["feature_importance"].head(8).iloc[::-1]
    axes[2].barh(fi["feature"], fi["importance"] * 100.0, color=plt.cm.Blues(np.linspace(0.45, 0.9, len(fi))))
    axes[2].set_xlabel("Aggregated Importance (%)")
    axes[2].set_title("(C) Top-8 Grouped Feature Importance", fontweight="bold")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_classifier_evaluation.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 4: K-Means Customer Personas (2D PCA + Behavioral Summary)
    df_cl = cl_res["df_clustered"]
    summ = cl_res["summary"]
    sil = cl_res["metrics"]["silhouette_score"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=200)

    sample_cl = df_cl.sample(n=min(6000, len(df_cl)), random_state=42)
    sns.scatterplot(
        data=sample_cl,
        x="pca_x",
        y="pca_y",
        hue="persona_name",
        palette="Set2",
        alpha=0.55,
        s=14,
        linewidth=0,
        ax=axes[0],
    )
    axes[0].set_title(f"(A) 4 Customer Personas in 2D PCA Space (Silhouette = {sil:.3f})", fontweight="bold")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=7.8, loc="upper right", title="Persona")

    bar_x = np.arange(len(summ))
    w = 0.35
    axes[1].bar(bar_x - w / 2, summ["booking_complete"] * 100.0, width=w, color="#2563EB", label="Booking Complete (%)")
    axes[1].bar(bar_x + w / 2, summ["total_extra_services"] * 10.0, width=w, color="#F59E0B", label="Avg Extra Services (×10)")
    axes[1].set_xticks(bar_x)
    axes[1].set_xticklabels([f"C{int(c)+1}\n({n:,})" for c, n in zip(summ["cluster"], summ["count"])], fontsize=9)
    axes[1].set_ylabel("Score / Rate")
    axes[1].set_title("(B) Conversion Rate vs. Ancillary Uptake by Segment", fontweight="bold")
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_customer_segments_pca.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    raw_path = os.path.join(DATA_DIR, "customer_booking.csv")
    out_path = os.path.join(DATA_DIR, "customer_booking_cleaned.csv")

    print("[1/5] Loading and cleaning dataset (row-wise, leakage-free)...")
    raw_df = load_data(raw_path)
    df = clean_and_enrich_data(raw_df)
    df.to_csv(out_path, index=False)
    print(f"      raw={raw_df.shape}, cleaned={df.shape}, duplicates_removed={len(raw_df) - len(df)}")

    print("[2/5] Mining Association Rules (FP-Growth / Apriori)...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    rules_summary, rules_d = build_rules_summary(df)
    with open(os.path.join(MODEL_DIR, "rules_summary.json"), "w", encoding="utf-8") as f:
        json.dump(rules_summary, f, ensure_ascii=False, indent=2)
    print(f"      default: {rules_summary['default_n_itemsets']} itemsets, {rules_summary['default_n_rules']} rules")

    print("[3/5] Training leakage-free Random Forest Classifier (QuantileCapper inside Pipeline)...")
    clf_res = train_booking_classifier(df, model_save_dir=MODEL_DIR)
    m = clf_res["metrics"]
    print(
        f"      ROC-AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | Recall={m['recall_complete']:.4f} "
        f"| Precision={m['precision_complete']:.4f} | F1={m['f1_complete']:.4f} | Caps={m['train_quantile_caps']}"
    )

    print("[4/5] Running K-Means Customer Segmentation (k=4) + Silhouette Score...")
    cl_res = perform_customer_clustering(df, n_clusters=4, model_save_dir=MODEL_DIR)
    print(f"      Silhouette={cl_res['metrics']['silhouette_score']:.4f}")
    print(
        cl_res["summary"][
            ["cluster", "persona_name", "count", "num_passengers", "purchase_lead", "length_of_stay", "flight_duration", "total_extra_services", "booking_complete"]
        ]
        .round(2)
        .to_string(index=False)
    )

    print("[5/5] Generating figures in reports/figures/...")
    generate_figures(df, rules_d, clf_res, cl_res)
    print("Done! Artifacts saved to models/ and reports/figures/.")


if __name__ == "__main__":
    main()
