"""Shared feature engineering for delivery-delay training and inference."""

from typing import Any

import pandas as pd

FEATURE_COLUMNS = [
    "price",
    "freight_value",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "customer_state_enc",
    "seller_state_enc",
    "purchase_month",
    "purchase_dow",
]

BASE_FEATURE_COLUMNS = [
    "price",
    "freight_value",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
    "purchase_month",
    "purchase_dow",
]

DAY_OF_WEEK_LABELS = {
    0: "Sunday (0)",
    1: "Monday (1)",
    2: "Tuesday (2)",
    3: "Wednesday (3)",
    4: "Thursday (4)",
    5: "Friday (5)",
    6: "Saturday (6)",
}

TARGET_COLUMN = "is_delayed"
GROUP_COLUMN = "order_id"


def postgres_day_of_week(value: Any) -> int:
    """Return PostgreSQL EXTRACT(DOW) numbering: Sunday=0 through Saturday=6."""
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("A valid purchase timestamp is required.")
    return int((timestamp.dayofweek + 1) % 7)


def engineer_order_features(
    df: pd.DataFrame, verbose: bool = True
) -> pd.DataFrame:
    """Create delay and purchase-time features, preserving the legacy in-place API."""
    if verbose:
        print("[Feature Engineering] Processing features...")
    result = df

    if {
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    }.issubset(result.columns):
        delivered = pd.to_datetime(
            result["order_delivered_customer_date"], errors="coerce"
        )
        estimated = pd.to_datetime(
            result["order_estimated_delivery_date"], errors="coerce"
        )
        result[TARGET_COLUMN] = (
            delivered.notna() & estimated.notna() & (delivered > estimated)
        ).astype("int8")

    timestamp_column = "order_purchase_timestamp"
    if timestamp_column in result.columns:
        timestamps = pd.to_datetime(result[timestamp_column], errors="coerce")
        calculated_month = timestamps.dt.month
        calculated_dow = (timestamps.dt.dayofweek + 1) % 7

        if "purchase_month" in result.columns:
            existing_month = pd.to_numeric(result["purchase_month"], errors="coerce")
            mismatch = existing_month.notna() & calculated_month.notna() & (
                existing_month != calculated_month
            )
            if mismatch.any():
                raise ValueError("SQL and Python purchase-month features disagree.")

        if "purchase_dow" in result.columns:
            existing_dow = pd.to_numeric(result["purchase_dow"], errors="coerce")
            mismatch = existing_dow.notna() & calculated_dow.notna() & (
                existing_dow != calculated_dow
            )
            if mismatch.any():
                raise ValueError("SQL and Python purchase-day features disagree.")

        result["purchase_month"] = calculated_month
        result["purchase_dow"] = calculated_dow
        result["purchase_hour"] = timestamps.dt.hour

    if verbose:
        print("[Feature Engineering] Features generated successfully!")
    return result


def _encode_state_values(values: pd.Series, encoder: Any) -> pd.Series:
    classes = [str(value).strip().upper() for value in encoder.classes_]
    mapping = {value: index for index, value in enumerate(classes)}
    normalized = values.astype("string").str.strip().str.upper()
    return normalized.map(mapping).fillna(-1).astype("int64")


def build_delay_feature_frame(
    df: pd.DataFrame,
    customer_encoder: Any,
    seller_encoder: Any,
) -> pd.DataFrame:
    """Build the exact ordered numeric model input used by all prediction paths."""
    result = engineer_order_features(df.copy(), verbose=False)
    required = set(BASE_FEATURE_COLUMNS) | {"customer_state", "seller_state"}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(f"Missing delivery-delay input columns: {missing}")

    result["customer_state_enc"] = _encode_state_values(
        result["customer_state"], customer_encoder
    )
    result["seller_state_enc"] = _encode_state_values(
        result["seller_state"], seller_encoder
    )

    features = result.loc[:, FEATURE_COLUMNS].copy()
    for name in FEATURE_COLUMNS:
        features[name] = pd.to_numeric(features[name], errors="raise")
    return features.fillna(0).astype("float64")


def validate_model_feature_compatibility(model: Any) -> None:
    """Reject loaded models whose learned input schema differs from this code."""
    model_feature_names = getattr(model, "feature_names_in_", None)
    if model_feature_names is not None and list(model_feature_names) != FEATURE_COLUMNS:
        raise ValueError(
            "The loaded model feature names/order do not match the current "
            "delivery-delay feature contract."
        )

    model_feature_count = getattr(model, "n_features_in_", len(FEATURE_COLUMNS))
    if model_feature_count != len(FEATURE_COLUMNS):
        raise ValueError(
            "The loaded model expects "
            f"{model_feature_count} features; {len(FEATURE_COLUMNS)} are provided."
        )
