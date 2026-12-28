"""Data loading, deterministic feature engineering, and transaction basket builder."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

LONG_HAUL_HOURS = 7.5
SHORT_HAUL_HOURS = 5.0


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw airline customer booking CSV with encoding fallback."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")
    try:
        return pd.read_csv(filepath, encoding="ISO-8859-1")
    except Exception:
        return pd.read_csv(filepath, encoding="utf-8", encoding_errors="replace")


def clean_and_enrich_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Deterministic row-wise cleaning and behavioral feature engineering.

    NOTE: Quantile outlier capping for classification is NOT applied globally here;
    instead, `QuantileCapper` inside `classification_model.py` fits strictly on X_train
    to prevent train/test distribution leakage.
    """
    df_clean = df.copy()

    if drop_duplicates:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    day_map = {
        "Mon": "Thứ 2",
        "Tue": "Thứ 3",
        "Wed": "Thứ 4",
        "Thu": "Thứ 5",
        "Fri": "Thứ 6",
        "Sat": "Thứ 7",
        "Sun": "Chủ Nhật",
    }
    df_clean["flight_day_vn"] = df_clean["flight_day"].map(day_map)
    df_clean["is_weekend"] = df_clean["flight_day"].isin(["Sat", "Sun"]).astype(int)

    df_clean["flight_haul_type"] = pd.cut(
        df_clean["flight_duration"],
        bins=[-np.inf, SHORT_HAUL_HOURS, LONG_HAUL_HOURS, np.inf],
        labels=["Chặng ngắn (<5h)", "Chặng trung bình (5-7.5h)", "Chặng dài (>=7.5h)"],
    )

    df_clean["purchase_lead_cat"] = pd.cut(
        df_clean["purchase_lead"],
        bins=[-np.inf, 7, 30, 90, np.inf],
        labels=["Đặt gấp (<=7 ngày)", "Đặt ngắn (8-30 ngày)", "Đặt vừa (31-90 ngày)", "Đặt sớm (>90 ngày)"],
    )

    df_clean["stay_cat"] = pd.cut(
        df_clean["length_of_stay"],
        bins=[-np.inf, 0, 4, 14, np.inf],
        labels=["Không lưu trú/1 ngày", "Kỳ nghỉ ngắn (1-4 ngày)", "Kỳ nghỉ chuẩn (5-14 ngày)", "Kỳ nghỉ dài (>14 ngày)"],
    )

    def _passenger_group(n: int) -> str:
        if n == 1:
            return "Khách đi một mình (Solo)"
        if n == 2:
            return "Khách đi đôi (Couple)"
        if 3 <= n <= 4:
            return "Gia đình nhỏ (3-4 người)"
        return "Đoàn đông (>=5 người)"

    df_clean["passenger_group"] = df_clean["num_passengers"].apply(_passenger_group)

    def _hour_slot(h: int) -> str:
        if 0 <= h < 6:
            return "Đêm / Sáng sớm (0h-6h)"
        if 6 <= h < 12:
            return "Buổi sáng (6h-12h)"
        if 12 <= h < 18:
            return "Buổi chiều (12h-18h)"
        return "Buổi tối (18h-24h)"

    df_clean["flight_time_slot"] = df_clean["flight_hour"].apply(_hour_slot)

    df_clean["total_extra_services"] = (
        df_clean["wants_extra_baggage"]
        + df_clean["wants_preferred_seat"]
        + df_clean["wants_in_flight_meals"]
    )

    def _bundle_label(row) -> str:
        bag = bool(row["wants_extra_baggage"])
        seat = bool(row["wants_preferred_seat"])
        meal = bool(row["wants_in_flight_meals"])
        if bag and seat and meal:
            return "Combo Đầy Đủ (Hành lý + Chỗ ngồi + Suất ăn)"
        if bag and seat:
            return "Combo Hành lý + Chỗ ngồi"
        if bag and meal:
            return "Combo Hành lý + Suất ăn"
        if seat and meal:
            return "Combo Chỗ ngồi + Suất ăn"
        if bag:
            return "Chỉ mua Hành lý thêm"
        if seat:
            return "Chỉ mua Chọn chỗ ngồi"
        if meal:
            return "Chỉ mua Suất ăn"
        return "Không chọn dịch vụ thêm"

    df_clean["service_bundle"] = df_clean.apply(_bundle_label, axis=1)
    return df_clean


def prepare_association_basket(df_clean: pd.DataFrame, include_context: bool = True) -> pd.DataFrame:
    """Build one-hot boolean transaction basket for Association Rule Mining."""
    basket = pd.DataFrame(index=df_clean.index)
    basket["DichVu_HanhLyThem"] = df_clean["wants_extra_baggage"] == 1
    basket["DichVu_ChoNgoiUuTien"] = df_clean["wants_preferred_seat"] == 1
    basket["DichVu_SuatAn"] = df_clean["wants_in_flight_meals"] == 1

    if include_context:
        basket["ChuyenBay_ChangDai"] = df_clean["flight_duration"] >= LONG_HAUL_HOURS
        basket["ChuyenBay_CuoiTuan"] = df_clean["is_weekend"] == 1
        basket["Nhom_KhachDiCung"] = df_clean["num_passengers"] >= 2
        basket["Ve_KhuHoi"] = df_clean["trip_type"] == "RoundTrip"
        basket["DatVe_TruocHon30Ngay"] = df_clean["purchase_lead"] > 30
        basket["LuuTru_Hon7Ngay"] = df_clean["length_of_stay"] > 7
        basket["DatCho_ThanhCong"] = df_clean["booking_complete"] == 1
        basket["Kenh_MobileApp"] = df_clean["sales_channel"] == "Mobile"

    return basket
