"""Pure helpers and shared SQL for dashboard calculations."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

FILTERED_ITEMS_CTE = """
WITH filtered_items AS (
    SELECT
        o.order_id,
        o.customer_id,
        c.customer_unique_id,
        c.customer_state,
        s.seller_id,
        s.seller_state,
        oi.order_item_id,
        oi.product_id,
        COALESCE(
            t.product_category_name_english,
            p.product_category_name,
            'Uncategorized'
        ) AS category_name,
        o.order_status,
        o.order_purchase_timestamp::timestamp AS purchase_timestamp,
        o.order_delivered_customer_date::timestamp AS delivered_timestamp,
        o.order_estimated_delivery_date::timestamp AS estimated_delivery_timestamp,
        oi.price,
        oi.freight_value
    FROM orders o
    JOIN order_items oi ON o.order_id = oi.order_id
    JOIN customers c ON o.customer_id = c.customer_id
    JOIN sellers s ON oi.seller_id = s.seller_id
    JOIN products p ON oi.product_id = p.product_id
    LEFT JOIN product_category_translation t
        ON p.product_category_name = t.product_category_name
    WHERE o.order_purchase_timestamp::date BETWEEN :start_date AND :end_date
      AND (:status = 'All' OR o.order_status = :status)
      AND (:cust_state = 'All' OR c.customer_state = :cust_state)
      AND (:sell_state = 'All' OR s.seller_state = :sell_state)
      AND (
          :category = 'All'
          OR COALESCE(
              t.product_category_name_english,
              p.product_category_name,
              'Uncategorized'
          ) = :category
      )
)
"""

SENTIMENT_LABELS = ("Negative", "Neutral", "Positive")


def _iso_date(value: Any) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def normalize_date_range(
    selected: Any,
    minimum: Any,
    maximum: Any,
) -> tuple[str | None, str | None]:
    """Normalize Streamlit's full, partial, cleared, or single-date selection."""
    if minimum is None or maximum is None or pd.isna(minimum) or pd.isna(maximum):
        return None, None

    fallback = (_iso_date(minimum), _iso_date(maximum))
    if not isinstance(selected, Sequence) or isinstance(selected, (str, bytes)):
        return fallback
    if len(selected) == 0:
        return fallback
    if len(selected) == 1:
        start = end = _iso_date(selected[0])
    else:
        start, end = _iso_date(selected[0]), _iso_date(selected[1])
    return (start, end) if start <= end else (end, start)


def dashboard_filter_params(
    start_date: str | None,
    end_date: str | None,
    status: str | None,
    customer_state: str | None,
    seller_state: str | None,
    category: str | None,
) -> dict[str, Any]:
    return {
        "start_date": start_date,
        "end_date": end_date,
        "status": status or "All",
        "cust_state": customer_state or "All",
        "sell_state": seller_state or "All",
        "category": category or "All",
    }


def calculate_kpis(items: pd.DataFrame) -> dict[str, float | int]:
    """Calculate item sales and an order-level AOV from filtered item rows."""
    required = {"order_id", "price", "freight_value"}
    missing = sorted(required - set(items.columns))
    if missing:
        raise ValueError(f"KPI input is missing required columns: {missing}")
    if items.empty:
        return {
            "total_orders": 0,
            "total_items": 0,
            "total_revenue": 0.0,
            "avg_order_val": 0.0,
        }

    values = items.copy()
    values["price"] = pd.to_numeric(values["price"], errors="coerce").fillna(0)
    values["freight_value"] = (
        pd.to_numeric(values["freight_value"], errors="coerce").fillna(0)
    )
    order_totals = values.groupby("order_id", dropna=True).agg(
        order_value=("price", lambda column: float(column.sum())),
        freight=("freight_value", lambda column: float(column.sum())),
    )
    order_totals["gross_order_value"] = (
        order_totals["order_value"] + order_totals["freight"]
    )
    return {
        "total_orders": int(len(order_totals)),
        "total_items": int(len(values)),
        "total_revenue": round(float(values["price"].sum()), 2),
        "avg_order_val": round(
            float(order_totals["gross_order_value"].mean()), 2
        ),
    }


def rank_top_n(
    records: pd.DataFrame,
    metric: str,
    limit: int = 10,
) -> pd.DataFrame:
    if limit < 1:
        raise ValueError("Top-N limit must be positive.")
    if metric not in records.columns:
        raise ValueError(f"Ranking data is missing metric column {metric!r}.")
    return (
        records.sort_values(
            [metric],
            ascending=False,
            kind="mergesort",
        )
        .head(limit)
        .reset_index(drop=True)
    )


def prepare_delivery_analytics(
    records: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Return one valid delivery population and count records excluded as invalid."""
    required = {
        "purchase_timestamp",
        "delivered_timestamp",
        "estimated_delivery_timestamp",
    }
    missing = sorted(required - set(records.columns))
    if missing:
        raise ValueError(f"Delivery data is missing date columns: {missing}")

    prepared = records.copy()
    purchase = pd.to_datetime(prepared["purchase_timestamp"], errors="coerce")
    delivered = pd.to_datetime(prepared["delivered_timestamp"], errors="coerce")
    estimated = pd.to_datetime(
        prepared["estimated_delivery_timestamp"], errors="coerce"
    )
    valid = (
        purchase.notna()
        & delivered.notna()
        & estimated.notna()
        & delivered.ge(purchase)
        & estimated.ge(purchase)
    )
    excluded_count = int((~valid).sum())
    prepared = prepared.loc[valid].copy()
    purchase = purchase.loc[valid]
    delivered = delivered.loc[valid]
    estimated = estimated.loc[valid]

    prepared["delivery_days"] = (
        (delivered - purchase).dt.total_seconds() / 86400
    )
    prepared["delivery_status"] = np.select(
        [delivered < estimated, delivered == estimated],
        ["Early", "On Time"],
        default="Late",
    )
    return prepared, excluded_count


def summarize_delivery_by_group(
    records: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    required = {
        group_column,
        "order_id",
        "delivery_days",
        "delivery_status",
    }
    missing = sorted(required - set(records.columns))
    if missing:
        raise ValueError(f"Delivery summary is missing required columns: {missing}")
    if records.empty:
        return pd.DataFrame(
            columns=[
                group_column,
                "order_count",
                "average_delivery_days",
                "late_rate",
            ]
        )
    return (
        records.groupby(group_column, dropna=False, as_index=False)
        .agg(
            order_count=("order_id", "nunique"),
            average_delivery_days=("delivery_days", "mean"),
            late_rate=("delivery_status", lambda values: values.eq("Late").mean()),
        )
        .sort_values(["order_count", group_column], ascending=[False, True])
        .reset_index(drop=True)
    )


def _ntile_scores(
    customers: pd.DataFrame,
    column: str,
    ascending: bool,
) -> pd.Series:
    count = len(customers)
    if count == 0:
        return pd.Series(index=customers.index, dtype="int64")
    order = customers.sort_values(
        [column, "customer_unique_id"],
        ascending=[ascending, True],
        kind="mergesort",
    ).index
    base_size, remainder = divmod(count, 5)
    scores = pd.Series(index=order, dtype="int64")
    cursor = 0
    for tile in range(1, 6):
        tile_size = base_size + (1 if tile <= remainder else 0)
        scores.loc[order[cursor : cursor + tile_size]] = tile
        cursor += tile_size
    return scores.reindex(customers.index).astype("int64")


def calculate_rfm_segments(customer_metrics: pd.DataFrame) -> pd.DataFrame:
    """Assign one deterministic, non-overlapping RFM segment per unique customer."""
    required = {
        "customer_unique_id",
        "last_purchase_timestamp",
        "snapshot_date",
        "frequency",
        "monetary_value",
    }
    missing = sorted(required - set(customer_metrics.columns))
    if missing:
        raise ValueError(f"RFM data is missing required columns: {missing}")
    if customer_metrics.empty:
        return customer_metrics.assign(
            recency_days=pd.Series(dtype="int64"),
            r_score=pd.Series(dtype="int64"),
            f_score=pd.Series(dtype="int64"),
            m_score=pd.Series(dtype="int64"),
            segment=pd.Series(dtype="object"),
        )

    customers = customer_metrics.copy()
    if customers["customer_unique_id"].duplicated().any():
        raise ValueError("RFM input must contain one row per unique customer.")
    last_purchase = pd.to_datetime(
        customers["last_purchase_timestamp"], errors="coerce"
    )
    snapshot = pd.to_datetime(customers["snapshot_date"], errors="coerce")
    if last_purchase.isna().any() or snapshot.isna().any():
        raise ValueError("RFM dates must be valid before scoring.")
    customers["recency_days"] = (
        snapshot.dt.normalize() - last_purchase.dt.normalize()
    ).dt.days
    if (customers["recency_days"] < 0).any():
        raise ValueError("RFM snapshot date cannot precede a customer's last purchase.")

    customers["r_score"] = _ntile_scores(
        customers, "recency_days", ascending=False
    )
    customers["f_score"] = _ntile_scores(
        customers, "frequency", ascending=True
    )
    customers["m_score"] = _ntile_scores(
        customers, "monetary_value", ascending=True
    )

    conditions = [
        (customers["r_score"] >= 4)
        & (customers["f_score"] >= 4)
        & (customers["m_score"] >= 4),
        (customers["r_score"] >= 3) & (customers["f_score"] >= 3),
        (customers["r_score"] >= 4) & (customers["f_score"] <= 2),
        (customers["r_score"] <= 2) & (customers["f_score"] >= 3),
        (customers["r_score"] <= 2)
        & (customers["f_score"] <= 2)
        & (customers["m_score"] <= 2),
    ]
    labels = [
        "Champions",
        "Loyal Customers",
        "Recent New Customers",
        "At Risk / Churning High Value",
        "Lost Customers",
    ]
    customers["segment"] = np.select(
        conditions,
        labels,
        default="Potential / Average Spenders",
    )
    return customers


def summarize_customer_analytics(
    scored_customers: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    required = {
        "customer_unique_id",
        "frequency",
        "monetary_value",
        "segment",
        "snapshot_date",
    }
    missing = sorted(required - set(scored_customers.columns))
    if missing:
        raise ValueError(f"Customer summary is missing required columns: {missing}")
    if scored_customers.empty:
        return (
            pd.DataFrame(
                columns=["segment", "customer_count", "total_segment_revenue"]
            ),
            {
                "total_customers": 0,
                "repeat_customers": 0,
                "repeat_customer_rate": 0.0,
                "average_purchase_frequency": 0.0,
                "snapshot_date": None,
            },
        )

    segments = (
        scored_customers.groupby("segment", as_index=False)
        .agg(
            customer_count=("customer_unique_id", "nunique"),
            total_segment_revenue=("monetary_value", "sum"),
        )
        .sort_values(["customer_count", "segment"], ascending=[False, True])
        .reset_index(drop=True)
    )
    total_customers = int(scored_customers["customer_unique_id"].nunique())
    repeat_customers = int(
        scored_customers.loc[
            scored_customers["frequency"].gt(1), "customer_unique_id"
        ].nunique()
    )
    snapshot = pd.to_datetime(
        scored_customers["snapshot_date"], errors="coerce"
    ).dropna()
    return segments, {
        "total_customers": total_customers,
        "repeat_customers": repeat_customers,
        "repeat_customer_rate": (
            repeat_customers / total_customers if total_customers else 0.0
        ),
        "average_purchase_frequency": float(
            scored_customers.groupby("customer_unique_id")["frequency"].first().mean()
        ),
        "snapshot_date": snapshot.iloc[0].date().isoformat() if not snapshot.empty else None,
    }


def sentiment_distribution(scores: pd.Series) -> dict[str, int]:
    numeric_scores = pd.to_numeric(scores, errors="coerce")
    valid = numeric_scores[numeric_scores.isin([1, 2, 3, 4, 5])]
    labels = pd.Series(index=valid.index, dtype="object")
    labels.loc[valid.isin([1, 2])] = "Negative"
    labels.loc[valid.eq(3)] = "Neutral"
    labels.loc[valid.isin([4, 5])] = "Positive"
    counts = labels.value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    return {label: int(counts.loc[label]) for label in SENTIMENT_LABELS}
