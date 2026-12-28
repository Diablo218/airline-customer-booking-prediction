"""Customer Segmentation (K-Means + PCA + Silhouette evaluation) module."""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PERSONA_LONG_HAUL = "Long-Haul Full-Combo Travelers"
PERSONA_SHORT_HAUL = "Short/Mid-Haul Low-Ancillary Travelers"
PERSONA_FAMILY = "Family / Group Early Planners"
PERSONA_LONG_STAY = "Extended-Stay Travelers"

PERSONA_STRATEGIES = {
    PERSONA_LONG_HAUL: "Bundle Full Combo (baggage + preferred seat + meal) upfront during flight selection; promote cabin upgrades/lounge access.",
    PERSONA_SHORT_HAUL: "High conversion rate with minimal ancillary uptake: offer low-friction mini bundles (baggage or meal add-on) to lift ancillary revenue.",
    PERSONA_FAMILY: "Promote adjacent seat blocks, group baggage discounts, and early-bird reminders given multi-month booking lead times.",
    PERSONA_LONG_STAY: "Extended stays (>100 days avg): offer expanded baggage allowances and flexible return-date change waivers.",
}


def name_personas(cluster_summary: pd.DataFrame) -> dict[int, str]:
    """Deterministically assign 4 distinct personas based on dominant behavioral traits."""
    personas: dict[int, str] = {}
    if len(cluster_summary) != 4:
        for _, row in cluster_summary.iterrows():
            personas[int(row["cluster"])] = f"Customer Segment {int(row['cluster']) + 1}"
        return personas

    remaining = cluster_summary.set_index("cluster")

    c = int(remaining["num_passengers"].idxmax())
    personas[c] = PERSONA_FAMILY
    remaining = remaining.drop(index=c)

    c = int(remaining["length_of_stay"].idxmax())
    personas[c] = PERSONA_LONG_STAY
    remaining = remaining.drop(index=c)

    c = int(remaining["flight_duration"].idxmax())
    personas[c] = PERSONA_LONG_HAUL
    remaining = remaining.drop(index=c)

    personas[int(remaining.index[0])] = PERSONA_SHORT_HAUL
    return personas


def perform_customer_clustering(
    df: pd.DataFrame,
    n_clusters: int = 4,
    model_save_dir: str | None = None,
) -> dict:
    """Cluster airline customers using K-Means (with 99.5% capping solely for centroid stability)."""
    df_work = df.copy()
    lead_cap = float(df_work["purchase_lead"].quantile(0.995))
    stay_cap = float(df_work["length_of_stay"].quantile(0.995))
    df_work["purchase_lead_capped"] = np.minimum(df_work["purchase_lead"], lead_cap)
    df_work["length_of_stay_capped"] = np.minimum(df_work["length_of_stay"], stay_cap)

    features = [
        "purchase_lead_capped",
        "length_of_stay_capped",
        "flight_duration",
        "num_passengers",
        "total_extra_services",
    ]
    X = df_work[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    sil_score = float(silhouette_score(X_scaled, labels, sample_size=min(10000, len(X_scaled)), random_state=42))

    df_work["cluster"] = labels
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    df_work["pca_x"] = pca_coords[:, 0]
    df_work["pca_y"] = pca_coords[:, 1]

    cluster_summary = (
        df_work.groupby("cluster")
        .agg(
            count=("cluster", "size"),
            num_passengers=("num_passengers", "mean"),
            purchase_lead=("purchase_lead_capped", "mean"),
            length_of_stay=("length_of_stay_capped", "mean"),
            flight_duration=("flight_duration", "mean"),
            wants_extra_baggage=("wants_extra_baggage", "mean"),
            wants_preferred_seat=("wants_preferred_seat", "mean"),
            wants_in_flight_meals=("wants_in_flight_meals", "mean"),
            total_extra_services=("total_extra_services", "mean"),
            booking_complete=("booking_complete", "mean"),
            internet_share=("sales_channel", lambda x: (x == "Internet").mean()),
            roundtrip_share=("trip_type", lambda x: (x == "RoundTrip").mean()),
        )
        .reset_index()
    )

    personas = name_personas(cluster_summary)
    df_work["persona_name"] = df_work["cluster"].map(personas)
    cluster_summary["persona_name"] = cluster_summary["cluster"].map(personas)
    cluster_summary["strategy"] = cluster_summary["persona_name"].map(PERSONA_STRATEGIES).fillna(
        "Design tailored ancillary bundles and personalized campaign outreach."
    )

    meta = {
        "n_clusters": int(n_clusters),
        "silhouette_score": round(sil_score, 4),
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "inertia": round(float(kmeans.inertia_), 2),
    }

    if model_save_dir:
        os.makedirs(model_save_dir, exist_ok=True)
        joblib.dump(kmeans, os.path.join(model_save_dir, "kmeans_cluster.joblib"), compress=3)
        joblib.dump(scaler, os.path.join(model_save_dir, "cluster_scaler.joblib"), compress=3)
        cluster_summary.to_csv(os.path.join(model_save_dir, "cluster_summary.csv"), index=False)
        with open(os.path.join(model_save_dir, "cluster_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "model": kmeans,
        "scaler": scaler,
        "pca": pca,
        "features": features,
        "summary": cluster_summary,
        "personas": personas,
        "df_clustered": df_work,
        "metrics": meta,
    }
