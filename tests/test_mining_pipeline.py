"""Automated pytest suite for airline booking data mining & leakage-free ML pipeline."""

import json
import os

import joblib
import pandas as pd
import pytest
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.association_rules import mine_rules, recommend_services
from src.classification_model import FEATURE_COLS, QuantileCapper, predict_single_booking
from src.clustering_model import perform_customer_clustering
from src.data_preprocessing import DATA_DIR, clean_and_enrich_data, load_data, prepare_association_basket

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")


def test_quantile_capper_fits_strictly_on_train():
    train = pd.DataFrame({"purchase_lead": [10, 20, 30, 40, 50], "length_of_stay": [1, 2, 3, 4, 5]})
    test = pd.DataFrame({"purchase_lead": [500, 15], "length_of_stay": [999, 2]})

    capper = QuantileCapper(columns=("purchase_lead", "length_of_stay"), quantile=0.90)
    capper.fit(train)
    transformed = capper.transform(test)

    # Cap must come from train (<= 50 and <= 5), NOT influenced by test outliers (500, 999)
    assert transformed["purchase_lead"].iloc[0] == pytest.approx(capper.caps_["purchase_lead"])
    assert transformed["purchase_lead"].iloc[0] <= 50.0
    assert transformed["length_of_stay"].iloc[0] <= 5.0
    assert transformed["purchase_lead"].iloc[1] == 15.0


def test_clean_and_enrich_deduplicates_and_creates_features():
    raw_df = load_data(os.path.join(DATA_DIR, "customer_booking.csv"))
    clean_df = clean_and_enrich_data(raw_df)
    assert len(clean_df) < len(raw_df)
    assert clean_df.duplicated().sum() == 0
    for col in ["flight_haul_type", "total_extra_services", "service_bundle", "is_weekend"]:
        assert col in clean_df.columns


def test_association_rules_native_and_recommender():
    raw_df = load_data(os.path.join(DATA_DIR, "customer_booking.csv")).head(2000)
    clean_df = clean_and_enrich_data(raw_df)
    basket = prepare_association_basket(clean_df, include_context=True)

    freq, rules = mine_rules(basket, algorithm="native", min_support=0.08, min_confidence=0.35, min_lift=1.1)
    assert not freq.empty
    assert not rules.empty
    assert (rules["lift"] >= 1.1).all()

    recs = recommend_services(["DichVu_ChoNgoiUuTien", "ChuyenBay_ChangDai"], rules, top_k=3)
    assert isinstance(recs, list)


def test_saved_pipeline_reproduces_metrics_and_handles_unseen_categories():
    pipe_path = os.path.join(MODEL_DIR, "rf_booking_pipeline.joblib")
    metrics_path = os.path.join(MODEL_DIR, "model_metrics.json")
    assert os.path.exists(pipe_path), "Run `python -m src.train_all` first."
    assert os.path.exists(metrics_path)

    pipeline = joblib.load(pipe_path)
    with open(metrics_path, encoding="utf-8") as f:
        saved = json.load(f)

    raw_df = load_data(os.path.join(DATA_DIR, "customer_booking.csv"))
    clean_df = clean_and_enrich_data(raw_df)
    X = clean_df[FEATURE_COLS]
    y = clean_df["booking_complete"].astype(int)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = pipeline.predict(X_test)
    assert round(float(roc_auc_score(y_test, probs)), 4) == pytest.approx(saved["roc_auc"], abs=1e-4)
    assert round(float(recall_score(y_test, preds)), 4) == pytest.approx(saved["recall_complete"], abs=1e-4)

    # Unseen route & origin + extreme purchase_lead must work cleanly without crashing
    res = predict_single_booking(
        pipeline,
        {
            "num_passengers": 2,
            "purchase_lead": 9999,
            "length_of_stay": 500,
            "flight_hour": 14,
            "flight_duration": 8.5,
            "wants_extra_baggage": 1,
            "wants_preferred_seat": 1,
            "wants_in_flight_meals": 1,
            "sales_channel": "Internet",
            "trip_type": "RoundTrip",
            "flight_day": "Fri",
            "booking_origin": "UNSEEN_COUNTRY",
            "route": "ZZZYYY",
        },
    )
    assert 0.0 <= res["probability_complete"] <= 1.0


def test_kmeans_clustering_creates_four_distinct_personas():
    raw_df = load_data(os.path.join(DATA_DIR, "customer_booking.csv")).head(4000)
    clean_df = clean_and_enrich_data(raw_df)
    res = perform_customer_clustering(clean_df, n_clusters=4, model_save_dir=None)
    assert len(set(res["personas"].values())) == 4
    assert -1.0 < res["metrics"]["silhouette_score"] < 1.0
