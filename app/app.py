#!/usr/bin/env python3
"""Airline Customer Behavior Miner — Interactive Streamlit Dashboard.

Run from repository root:
    streamlit run app/app.py
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.association_rules import mine_rules, recommend_services
from src.classification_model import predict_single_booking, train_booking_classifier
from src.clustering_model import perform_customer_clustering
from src.data_preprocessing import clean_and_enrich_data, load_data, prepare_association_basket

st.set_page_config(
    page_title="Airline Customer Behavior Miner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header { font-size: 2.1rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0.4rem; }
    .sub-header { font-size: 1.05rem; color: #4B5563; margin-bottom: 1.3rem; }
    .highlight-box { background-color: #EFF6FF; border-left: 4px solid #3B82F6; padding: 12px 18px; border-radius: 4px; margin-bottom: 1rem; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    cleaned_file = os.path.join(project_root, "data", "customer_booking_cleaned.csv")
    raw_file = os.path.join(project_root, "data", "customer_booking.csv")
    if os.path.exists(cleaned_file):
        return pd.read_csv(cleaned_file)
    df_clean = clean_and_enrich_data(load_data(raw_file))
    df_clean.to_csv(cleaned_file, index=False)
    return df_clean


@st.cache_data
def get_mined_rules(min_supp: float, min_conf: float, min_lift: float, include_ctx: bool):
    df = get_dataset()
    basket = prepare_association_basket(df, include_context=include_ctx)
    return mine_rules(basket, min_support=min_supp, min_confidence=min_conf, min_lift=min_lift)


@st.cache_resource
def get_ml_classifier():
    df = get_dataset()
    save_dir = os.path.join(project_root, "models")
    pipe_path = os.path.join(save_dir, "rf_booking_pipeline.joblib")
    feat_path = os.path.join(save_dir, "feature_importance.csv")
    metrics_path = os.path.join(save_dir, "model_metrics.json")
    if os.path.exists(pipe_path) and os.path.exists(feat_path) and os.path.exists(metrics_path):
        try:
            pipeline = joblib.load(pipe_path)
            feat_df = pd.read_csv(feat_path)
            with open(metrics_path, encoding="utf-8") as f:
                metrics = json.load(f)
            return {
                "pipeline": pipeline,
                "feature_importance": feat_df,
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "metrics": metrics,
            }
        except Exception:
            pass
    return train_booking_classifier(df, model_save_dir=save_dir)


@st.cache_resource
def get_clustering_results(n_clusters: int = 4):
    df = get_dataset()
    return perform_customer_clustering(df, n_clusters=n_clusters, model_save_dir=os.path.join(project_root, "models"))


def load_rules_summary():
    path = os.path.join(project_root, "models", "rules_summary.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


df = get_dataset()

st.sidebar.title("✈️ Airline Behavior Miner")
st.sidebar.caption("Data Mining & ML Dashboard")
st.sidebar.markdown("---")

menu_options = [
    "🏠 1. Overview",
    "📊 2. Exploratory Data Analysis",
    "🔍 3. Association Rules (Apriori / FP-Growth)",
    "🎁 4. Smart Ancillary Bundle Recommender",
    "🔮 5. Booking Completion Classifier (ML)",
    "👥 6. Customer Segmentation (K-Means)",
]
menu = st.sidebar.radio("Navigation:", menu_options)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Contributors:**\n"
    "- Nguyễn Đình Khôi\n"
    "- Nguyễn Huy Tùng\n"
    "- Lê Công Thiện"
)

if menu == "🏠 1. Overview":
    st.markdown('<div class="main-header">Airline Customer Behavior & Booking Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">End-to-end Association Rule Mining, Leakage-Free Booking Prediction & K-Means Segmentation</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            """
        <div class="highlight-box">
            <b>Project Objective:</b> Analyze 50,000 international airline booking records to uncover cross-sell ancillary service patterns
            (extra baggage, preferred seat, in-flight meals), predict booking completion under strong class imbalance (~15% positive rate),
            and segment travelers into actionable marketing personas.
        </div>
        """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
        - **Leakage-Free Preprocessing:** Deduplicates 719 exact repeats; fits 99.5% quantile outlier capping (`QuantileCapper`) and `OneHotEncoder` strictly inside the training `Pipeline`.
        - **Association Rule Mining:** Runs FP-Growth / Apriori (plus dependency-free native fallback) to discover high-lift ancillary bundles.
        - **Imbalanced Classification:** Balanced Random Forest evaluated with ROC-AUC, PR-AUC, Recall, Precision, F1, and FP/FN error analysis.
        - **Customer Segmentation:** 4-cluster K-Means validated with Silhouette Score and 2D PCA visualization.
        """
        )

    with col2:
        st.subheader("Contributors")
        st.table(
            pd.DataFrame(
                {
                    "Name": ["Nguyễn Đình Khôi", "Nguyễn Huy Tùng", "Lê Công Thiện"],
                    "Focus": ["Web App & Integration", "Association Rules", "Preprocessing & ML"],
                }
            )
        )
        st.metric("Raw Records", "50,000")
        st.metric("Cleaned Records", f"{len(df):,}", delta=f"-{50000 - len(df):,} duplicates", delta_color="off")

elif menu == "📊 2. Exploratory Data Analysis":
    st.markdown('<div class="main-header">Exploratory Data Analysis (EDA)</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Cleaned Bookings", f"{len(df):,}")
    k2.metric("Booking Complete", f"{df['booking_complete'].mean()*100:.1f}%")
    k3.metric("Extra Baggage", f"{df['wants_extra_baggage'].mean()*100:.1f}%")
    k4.metric("Preferred Seat", f"{df['wants_preferred_seat'].mean()*100:.1f}%")
    k5.metric("In-Flight Meals", f"{df['wants_in_flight_meals'].mean()*100:.1f}%")
    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Ancillary Service Bundle Distribution")
        st.bar_chart(df["service_bundle"].value_counts())
    with c2:
        st.subheader("Service Adoption by Flight Haul Duration")
        haul = df.groupby("flight_haul_type", observed=False)[["wants_extra_baggage", "wants_preferred_seat", "wants_in_flight_meals"]].mean() * 100
        haul.columns = ["Extra Baggage (%)", "Preferred Seat (%)", "In-Flight Meals (%)"]
        st.bar_chart(haul)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Sales Channel vs. Trip Type (%)")
        st.bar_chart(pd.crosstab(df["sales_channel"], df["trip_type"], normalize="index") * 100)
    with c4:
        st.subheader("Top 10 Booking Origins")
        st.bar_chart(df["booking_origin"].value_counts().head(10))

elif menu == "🔍 3. Association Rules (Apriori / FP-Growth)":
    st.markdown('<div class="main-header">Association Rule Mining</div>', unsafe_allow_html=True)
    cc1, cc2, cc3, cc4 = st.columns(4)
    min_supp = cc1.slider("Min Support", 0.03, 0.50, 0.08, 0.01)
    min_conf = cc2.slider("Min Confidence", 0.10, 0.90, 0.35, 0.05)
    min_lift = cc3.slider("Min Lift", 1.0, 2.5, 1.2, 0.1)
    include_ctx = cc4.checkbox("Include context items (Long-haul, Early, Group...)", value=True)

    freq_df, rules_df = get_mined_rules(min_supp, min_conf, min_lift, include_ctx)
    r1, r2 = st.columns(2)
    r1.metric("Frequent Itemsets", f"{len(freq_df):,}")
    r2.metric("Association Rules", f"{len(rules_df):,}")

    if not rules_df.empty:
        disp = rules_df.copy()
        disp["Antecedents"] = disp["antecedents"].apply(lambda x: ", ".join(sorted(x)))
        disp["Consequents"] = disp["consequents"].apply(lambda x: ", ".join(sorted(x)))
        disp["Support"] = disp["support"].round(3)
        disp["Confidence"] = disp["confidence"].round(3)
        disp["Lift"] = disp["lift"].round(3)
        st.dataframe(disp[["Antecedents", "Consequents", "Support", "Confidence", "Lift"]].head(30), use_container_width=True, hide_index=True)

elif menu == "🎁 4. Smart Ancillary Bundle Recommender":
    st.markdown('<div class="main-header">Smart Ancillary Bundle Recommender</div>', unsafe_allow_html=True)
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("Current Cart & Trip Context")
        chosen = []
        if st.checkbox("Extra Baggage", value=True):
            chosen.append("DichVu_HanhLyThem")
        if st.checkbox("Preferred Seat", value=False):
            chosen.append("DichVu_ChoNgoiUuTien")
        if st.checkbox("In-Flight Meals", value=False):
            chosen.append("DichVu_SuatAn")
        if st.checkbox("Long-haul flight (>= 7.5h)", value=True):
            chosen.append("ChuyenBay_ChangDai")
        if st.checkbox("Group travel (>= 2 passengers)", value=False):
            chosen.append("Nhom_KhachDiCung")
        if st.checkbox("Extended stay (> 7 days)", value=True):
            chosen.append("LuuTru_Hon7Ngay")

    with col_s2:
        st.subheader("Recommended Add-ons (Ranked by Lift)")
        if chosen:
            _, rules_df = get_mined_rules(0.05, 0.25, 1.0, True)
            recs = recommend_services(chosen, rules_df, top_k=3)
            if recs:
                for i, r in enumerate(recs, 1):
                    st.success(
                        f"**#{i}: {r['recommended_services']}**  \n"
                        f"Rule: `{r['based_on']}` | Confidence: **{r['confidence']*100:.1f}%** | Lift: **{r['lift']:.2f}×**"
                    )
            else:
                st.info("No new add-on recommendations for the current selection.")

elif menu == "🔮 5. Booking Completion Classifier (ML)":
    st.markdown('<div class="main-header">Booking Completion Prediction (Leakage-Free Pipeline)</div>', unsafe_allow_html=True)
    ml_res = get_ml_classifier()
    m = ml_res["metrics"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
    c2.metric("PR-AUC", f"{m['pr_auc']:.4f}")
    c3.metric("Recall (Complete)", f"{m['recall_complete']*100:.1f}%")
    c4.metric("F1 (Complete)", f"{m['f1_complete']:.3f}")
    st.caption(
        f"Class imbalance: only {m['positive_rate']*100:.1f}% bookings complete (majority baseline accuracy = {m['baseline_accuracy']*100:.1f}%). "
        f"Balanced Random Forest achieves {m['recall_complete']*100:.1f}% recall with train-only 99.5% outlier caps: {m.get('train_quantile_caps', {})}."
    )

    st.subheader("Grouped Feature Importance")
    st.bar_chart(ml_res["feature_importance"].head(8).set_index("feature"))

    st.markdown("---")
    st.subheader("Interactive Single-Booking Prediction")
    with st.form("predict_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            p_passengers = st.number_input("Passengers:", 1, 9, 2)
            p_lead = st.slider("Purchase Lead (days):", 1, 365, 45)
            p_stay = st.slider("Length of Stay (days):", 0, 90, 7)
        with f2:
            p_duration = st.slider("Flight Duration (hours):", 4.0, 10.0, 6.5, 0.5)
            p_hour = st.slider("Flight Hour (0–23):", 0, 23, 10)
            p_channel = st.selectbox("Sales Channel:", ["Internet", "Mobile"])
        with f3:
            p_trip = st.selectbox("Trip Type:", ["RoundTrip", "OneWay", "CircleTrip"])
            p_origin = st.selectbox("Booking Origin:", df["booking_origin"].value_counts().index.tolist())
            p_route = st.selectbox("Route:", df["route"].value_counts().index.tolist())
            p_day = st.selectbox("Flight Day:", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            p_bag = st.checkbox("Extra Baggage", value=True)
            p_seat = st.checkbox("Preferred Seat", value=False)
            p_meal = st.checkbox("In-Flight Meals", value=True)
        submitted = st.form_submit_button("🚀 Predict Conversion Probability")

    if submitted:
        pred = predict_single_booking(
            ml_res["pipeline"],
            {
                "num_passengers": p_passengers,
                "purchase_lead": p_lead,
                "length_of_stay": p_stay,
                "flight_hour": p_hour,
                "flight_duration": p_duration,
                "wants_extra_baggage": int(p_bag),
                "wants_preferred_seat": int(p_seat),
                "wants_in_flight_meals": int(p_meal),
                "sales_channel": p_channel,
                "trip_type": p_trip,
                "flight_day": p_day,
                "booking_origin": p_origin,
                "route": p_route,
            },
        )
        prob = pred["probability_percent"]
        if prob >= 50.0:
            st.success(f"High completion likelihood — Predicted probability: **{prob}%**")
        else:
            st.warning(f"Elevated cart-abandonment risk — Predicted probability: **{prob}%**")

elif menu == "👥 6. Customer Segmentation (K-Means)":
    st.markdown('<div class="main-header">Customer Segmentation (K-Means)</div>', unsafe_allow_html=True)
    cluster_res = get_clustering_results(n_clusters=4)
    st.metric("Silhouette Score (k=4)", f"{cluster_res['metrics']['silhouette_score']:.4f}")
    summ = cluster_res["summary"]
    st.dataframe(
        summ[["cluster", "persona_name", "count", "num_passengers", "purchase_lead", "length_of_stay", "flight_duration", "total_extra_services", "booking_complete"]],
        use_container_width=True,
        hide_index=True,
    )
    for _, row in summ.iterrows():
        with st.expander(f"Segment {int(row['cluster']) + 1}: {row['persona_name']} ({int(row['count']):,} bookings)"):
            st.markdown(
                f"- **Conversion Rate:** {row['booking_complete']*100:.1f}% | **Avg Extra Services:** {row['total_extra_services']:.2f}\n"
                f"- **Recommended Strategy:** {row['strategy']}"
            )
