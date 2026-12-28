# Airline Customer Booking Prediction & Behavioral Mining

An end-to-end Data Mining and Machine Learning project analyzing **50,000 international airline bookings** (`49,281` deduplicated records) across three complementary pillars:

1. **Association Rule Mining (FP-Growth / Apriori + Native Fallback):** Discovers actionable ancillary service bundles (extra baggage, preferred seat, in-flight meals) and powers a cross-sell recommender.
2. **Leakage-Free Booking Conversion Prediction (`scikit-learn` Pipeline):** Predicts `booking_complete` under strong class imbalance (`15.0%` positive rate) with train-only quantile outlier capping (`QuantileCapper`), ROC-AUC/PR-AUC evaluation, and FP/FN error analysis.
3. **Customer Segmentation (K-Means + PCA + Silhouette):** Segments travelers into 4 distinct marketing personas with tailored ancillary strategies.

All three components are exposed through a 6-page interactive **Streamlit** dashboard (`app/app.py`) and verified by an automated `pytest` suite (`tests/test_mining_pipeline.py`).

---

## Key Results (Single Source of Truth)

### 1. Ancillary Service Uptake & Association Rules (`49,281` Cleaned Bookings)

- Removed **719 exact duplicate records** from the raw 50,000-row dataset.
- At default thresholds (`min_support=0.08`, `min_confidence=0.35`, `min_lift=1.2`): **202 frequent itemsets** and **708 rules** (at broader exploration thresholds `0.05 / 0.25 / 1.0`: **303 itemsets**, **2,691 rules**).

| Highlighted Rule (Antecedent → Consequent) | Support | Confidence | Lift |
| :--- | :---: | :---: | :---: |
| `Preferred Seat` → `Extra Baggage + In-Flight Meals` | 17.5% | **59.1%** | **1.76×** |
| `Extended Stay (>7d) + Preferred Seat` → `In-Flight Meals` | 11.5% | **73.7%** | **1.73×** |
| `Long-Haul (>=7.5h) + Preferred Seat` → `In-Flight Meals` | 12.2% | **70.7%** | **1.66×** |

![Service Bundles and Haul Duration](reports/figures/fig1_service_bundles_and_haul.png)

### 2. Leakage-Free Booking Completion Classifier (Hold-out Test Set: `9,857` Bookings)

Because only **15.0%** of bookings complete, a trivial majority-class predictor reaches `85.01%` accuracy while catching `0%` of actual buyers. We evaluate a leakage-free `Pipeline(QuantileCapper → ColumnTransformer → RandomForestClassifier(class_weight='balanced'))` where 99.5% outlier caps (`purchase_lead ≤ 410`, `length_of_stay ≤ 217`) and one-hot encodings are fitted strictly on the `39,424`-row training split:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **ROC-AUC** | **0.7642** | Strong ranking separation across imbalanced classes |
| **PR-AUC (Average Precision)** | **0.3406** | `2.27×` over the `0.150` random baseline |
| **Recall (`booking_complete = 1`)** | **75.17%** | `1,111 / 1,478` completed bookings captured |
| **Precision (`booking_complete = 1`)** | **28.26%** | Deliberate recall-first trade-off (`class_weight='balanced'`) |
| **F1 (`booking_complete = 1`)** | **0.4108** | Accuracy = `67.67%` vs. `85.01%` trivial baseline |

![Classifier Evaluation](reports/figures/fig3_classifier_evaluation.png)

**Error Analysis & Limitations:**
- False Positives (`2,820`, mean predicted probability `0.562`) cluster heavily in high-volume, lower-conversion origins (`Malaysia`, `China`, `Indonesia`), while False Negatives (`367`, mean probability `0.428`) cluster in `Australia` and `South Korea`.
- Because both error pools sit close to the default `0.50` probability threshold, probability calibration + cost-sensitive threshold tuning and gradient-boosted trees (`LightGBM` / `CatBoost`) for high-cardinality `route` and `booking_origin` are clear next improvements.

### 3. Customer Segmentation (`K-Means, k = 4`)

Evaluated with `Silhouette Score = 0.2462` (reflecting continuous overlapping behavioral distributions typical of real retail/travel data; PCA 2D explains `51.5%` variance):

| Segment Persona | Bookings | Avg Passengers | Avg Lead (days) | Avg Stay (days) | Avg Flight (h) | Avg Services | Conversion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Long-Haul Full-Combo Travelers** | 19,485 | 1.30 | 58.1 | 19.3 | **8.51** | 1.63 | 12.1% |
| **Short/Mid-Haul Low-Ancillary Travelers** | 17,937 | 1.41 | 51.6 | 14.0 | 5.80 | 1.04 | **18.0%** |
| **Family / Group Early Planners** | 8,547 | **2.77** | **226.4** | 14.3 | 7.36 | 1.42 | 15.1% |
| **Extended-Stay Travelers** | 3,312 | 1.24 | 53.1 | **108.8** | 7.81 | **1.81** | 14.0% |

![Customer Segments PCA](reports/figures/fig4_customer_segments_pca.png)

<details>
<summary>View Association Rules Support–Confidence–Lift Scatter</summary>

![Association Rules Scatter](reports/figures/fig2_association_rules_scatter.png)

</details>

---

## Project Structure

```text
airline-customer-booking-prediction/
├── app/
│   └── app.py                         # 6-page interactive Streamlit dashboard
├── data/
│   └── customer_booking.csv           # Raw 50,000-record airline booking dataset
├── models/                            # Trained leakage-free pipeline, K-Means & JSON summaries
├── reports/figures/                   # 4 analytical figures regenerated by train_all.py
├── src/
│   ├── data_preprocessing.py          # Deduplication, feature enrichment & basket builder
│   ├── association_rules.py           # FP-Growth / Apriori + native fallback + recommender
│   ├── classification_model.py        # QuantileCapper + ColumnTransformer + Balanced RF Pipeline
│   ├── clustering_model.py            # K-Means segmentation, PCA & Silhouette evaluation
│   └── train_all.py                   # Single-command reproducible training & figure pipeline
├── tests/
│   └── test_mining_pipeline.py        # Automated pytest suite (5 tests)
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
git clone https://github.com/Diablo218/airline-customer-booking-prediction.git
cd airline-customer-booking-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Reproduce all models, metrics & figures from scratch
python -m src.train_all

# 2. Run automated verification tests
pytest -v

# 3. Launch the interactive Streamlit dashboard
streamlit run app/app.py
```

---

## Contributors

- **Nguyễn Đình Khôi** ([@Diablo218](https://github.com/Diablo218))
- **Nguyễn Huy Tùng**
- **Lê Công Thiện**

Licensed under the [MIT License](LICENSE).
