import ast
from pathlib import Path

import pandas as pd
import pytest

from python.dashboard_analytics import (
    FILTERED_ITEMS_CTE,
    calculate_kpis,
    calculate_rfm_segments,
    dashboard_filter_params,
    normalize_date_range,
    prepare_delivery_analytics,
    rank_top_n,
    sentiment_distribution,
    summarize_delivery_by_group,
    summarize_customer_analytics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = (PROJECT_ROOT / "python" / "app.py").read_text(encoding="utf-8")
APP_TREE = ast.parse(APP_SOURCE)


def _function_source(name):
    function = next(
        node
        for node in ast.walk(APP_TREE)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )
    return ast.get_source_segment(APP_SOURCE, function)


def test_global_filter_values_and_inclusive_date_range_normalization():
    assert normalize_date_range(
        (pd.Timestamp("2018-01-02").date(), pd.Timestamp("2018-01-05").date()),
        pd.Timestamp("2018-01-01").date(),
        pd.Timestamp("2018-12-31").date(),
    ) == ("2018-01-02", "2018-01-05")
    assert normalize_date_range(
        (pd.Timestamp("2018-01-03").date(),),
        pd.Timestamp("2018-01-01").date(),
        pd.Timestamp("2018-12-31").date(),
    ) == ("2018-01-03", "2018-01-03")
    assert normalize_date_range(
        (),
        pd.Timestamp("2018-01-01").date(),
        pd.Timestamp("2018-12-31").date(),
    ) == ("2018-01-01", "2018-12-31")
    assert normalize_date_range((), None, None) == (None, None)

    params = dashboard_filter_params(
        "2018-01-02", "2018-01-05", "delivered", "SP", "RJ", "health_beauty"
    )
    assert params == {
        "start_date": "2018-01-02",
        "end_date": "2018-01-05",
        "status": "delivered",
        "cust_state": "SP",
        "sell_state": "RJ",
        "category": "health_beauty",
    }
    assert "o.order_purchase_timestamp::date BETWEEN :start_date AND :end_date" in (
        FILTERED_ITEMS_CTE
    )
    for filter_clause in (
        "(:status = 'All' OR o.order_status = :status)",
        "(:cust_state = 'All' OR c.customer_state = :cust_state)",
        "(:sell_state = 'All' OR s.seller_state = :sell_state)",
        "OR COALESCE(",
    ):
        assert filter_clause in FILTERED_ITEMS_CTE


@pytest.mark.parametrize(
    "function_name",
    [
        "fetch_kpi_summary",
        "fetch_monthly_trends",
        "fetch_top_categories",
        "fetch_rfm_segments",
        "fetch_top_sellers",
        "fetch_top_products",
        "fetch_customer_state_distribution",
        "fetch_payment_analysis",
        "fetch_review_sentiment_distribution",
        "fetch_delivery_analytics",
        "fetch_delivery_by_category",
    ],
)
def test_filtered_dashboard_queries_share_global_filter_cte(function_name):
    source = _function_source(function_name)
    assert "FILTERED_ITEMS_CTE" in source
    assert "dashboard_filter_params(" in source


def test_kpi_aggregation_uses_order_level_aov_not_item_weighted_aov():
    items = pd.DataFrame(
        [
            {"order_id": "multi", "price": 10.0, "freight_value": 1.0},
            {"order_id": "multi", "price": 20.0, "freight_value": 2.0},
            {"order_id": "single", "price": 100.0, "freight_value": 10.0},
        ]
    )

    metrics = calculate_kpis(items)

    assert metrics == {
        "total_orders": 2,
        "total_items": 3,
        "total_revenue": 130.0,
        "avg_order_val": 71.5,
    }
    empty_metrics = calculate_kpis(
        pd.DataFrame(columns=["order_id", "price", "freight_value"])
    )
    assert empty_metrics["total_orders"] == 0
    assert empty_metrics["avg_order_val"] == 0.0
    query = _function_source("fetch_kpi_summary")
    assert "GROUP BY order_id" in query
    assert "AVG(order_value)" in query
    assert "LEFT JOIN order_totals" not in query


def test_top_n_category_and_seller_rankings_use_filtered_values():
    records = pd.DataFrame(
        {
            "name": ["lower", "top", "middle"],
            "sales_revenue": [12.0, 30.0, 20.0],
        }
    )

    top = rank_top_n(records, "sales_revenue", 2)

    assert top["name"].tolist() == ["top", "middle"]
    assert top["sales_revenue"].sum() == 50.0
    with pytest.raises(ValueError, match="positive"):
        rank_top_n(records, "sales_revenue", 0)
    assert "GROUP BY category_name" in _function_source("fetch_top_categories")
    assert "GROUP BY seller_id, seller_state" in _function_source("fetch_top_sellers")


def test_rfm_is_unique_per_customer_repeat_rate_and_segments_reconcile():
    snapshot = pd.Timestamp("2026-01-12")
    metrics = pd.DataFrame(
        [
            {
                "customer_unique_id": f"customer-{index:02}",
                "last_purchase_timestamp": snapshot - pd.Timedelta(days=index + 1),
                "snapshot_date": snapshot,
                "frequency": index + 1,
                "monetary_value": float((index + 1) * 100),
            }
            for index in range(10)
        ]
    )

    scored = calculate_rfm_segments(metrics)
    segments, summary = summarize_customer_analytics(scored)

    assert scored["customer_unique_id"].is_unique
    assert scored["recency_days"].min() == 1
    assert scored["recency_days"].max() == 10
    assert set(scored["r_score"].unique()) == {1, 2, 3, 4, 5}
    assert set(scored["f_score"].unique()) == {1, 2, 3, 4, 5}
    assert set(scored["m_score"].unique()) == {1, 2, 3, 4, 5}
    assert summary["total_customers"] == 10
    assert summary["repeat_customers"] == 9
    assert summary["repeat_customer_rate"] == 0.9
    assert summary["average_purchase_frequency"] == 5.5
    assert summary["snapshot_date"] == "2026-01-12"
    assert segments["customer_count"].sum() == summary["total_customers"]
    assert segments["total_segment_revenue"].sum() == 5500.0

    empty_segments, empty_summary = summarize_customer_analytics(
        pd.DataFrame(
            columns=[
                "customer_unique_id",
                "frequency",
                "monetary_value",
                "segment",
                "snapshot_date",
            ]
        )
    )
    assert empty_segments.empty
    assert empty_summary["total_customers"] == 0
    assert empty_summary["repeat_customer_rate"] == 0.0


def test_delivery_histogram_and_status_distribution_share_valid_population():
    records = pd.DataFrame(
        [
            {
                "purchase_timestamp": "2026-01-01",
                "delivered_timestamp": "2026-01-03",
                "estimated_delivery_timestamp": "2026-01-05",
            },
            {
                "purchase_timestamp": "2026-01-01",
                "delivered_timestamp": "2026-01-05",
                "estimated_delivery_timestamp": "2026-01-05",
            },
            {
                "purchase_timestamp": "2026-01-01",
                "delivered_timestamp": "2026-03-02",
                "estimated_delivery_timestamp": "2026-01-10",
            },
            {
                "purchase_timestamp": "2026-01-01",
                "delivered_timestamp": None,
                "estimated_delivery_timestamp": "2026-01-10",
            },
            {
                "purchase_timestamp": "2026-01-05",
                "delivered_timestamp": "2026-01-04",
                "estimated_delivery_timestamp": "2026-01-10",
            },
            {
                "purchase_timestamp": "invalid",
                "delivered_timestamp": "2026-01-04",
                "estimated_delivery_timestamp": "2026-01-10",
            },
        ]
    )

    valid, excluded = prepare_delivery_analytics(records)
    status_counts = valid["delivery_status"].value_counts()

    assert len(valid) == 3
    assert excluded == 3
    assert set(valid["delivery_status"]) == {"Early", "On Time", "Late"}
    assert valid["delivery_days"].max() > 45
    assert int(status_counts.sum()) == len(valid)
    assert "delivery_days\"] <= 45" not in APP_SOURCE
    assert "deliv_df,\n                x=\"delivery_days\"" in APP_SOURCE
    assert "deliv_df[\"delivery_status\"]" in APP_SOURCE
    assert '"Early": "#38BDF8"' in APP_SOURCE
    assert '"On Time": "#34D399"' in APP_SOURCE
    assert '"Late": "#F87171"' in APP_SOURCE
    assert "Early / On-Time / Late Deliveries" in APP_SOURCE

    empty, empty_excluded = prepare_delivery_analytics(
        pd.DataFrame(
            columns=[
                "purchase_timestamp",
                "delivered_timestamp",
                "estimated_delivery_timestamp",
            ]
        )
    )
    assert empty.empty
    assert empty_excluded == 0


def test_delivery_group_summaries_use_distinct_order_counts():
    valid, _ = prepare_delivery_analytics(
        pd.DataFrame(
            [
                {
                    "order_id": "one",
                    "category_name": "A",
                    "customer_state": "SP",
                    "purchase_timestamp": "2026-01-01",
                    "delivered_timestamp": "2026-01-04",
                    "estimated_delivery_timestamp": "2026-01-03",
                },
                {
                    "order_id": "two",
                    "category_name": "A",
                    "customer_state": "SP",
                    "purchase_timestamp": "2026-01-01",
                    "delivered_timestamp": "2026-01-02",
                    "estimated_delivery_timestamp": "2026-01-04",
                },
                {
                    "order_id": "three",
                    "category_name": "B",
                    "customer_state": "RJ",
                    "purchase_timestamp": "2026-01-01",
                    "delivered_timestamp": "2026-01-05",
                    "estimated_delivery_timestamp": "2026-01-05",
                },
            ]
        )
    )

    by_state = summarize_delivery_by_group(valid, "customer_state")
    by_category = summarize_delivery_by_group(valid, "category_name")

    assert by_state.set_index("customer_state")["order_count"].to_dict() == {
        "SP": 2,
        "RJ": 1,
    }
    state_sp = by_state.set_index("customer_state").loc["SP"]
    assert state_sp["late_rate"] == 0.5
    assert by_category["order_count"].sum() == 3


def test_review_score_sentiment_mapping_and_no_text_logging():
    counts = sentiment_distribution(
        pd.Series([1, 2, 3, 4, 5, None, 0, "invalid"])
    )
    assert counts == {"Negative": 2, "Neutral": 1, "Positive": 2}

    query = _function_source("fetch_review_sentiment_distribution")
    assert "COUNT(DISTINCT r.review_id)" in query
    assert "review_comment_message" not in query
    assert "Production aggregate and per-class evaluation metrics are unavailable" in (
        APP_SOURCE
    )


def test_payment_query_is_order_level_and_labeled_as_unallocated():
    query = _function_source("fetch_payment_analysis")
    assert "FROM order_payments p" in query
    assert "SELECT DISTINCT order_id FROM filtered_items" in query
    assert "COUNT(DISTINCT p.order_id)" in query
    assert "not allocated to a selected product category" in APP_SOURCE


def test_prediction_lab_uses_production_defaults_without_fabricated_diagnostics():
    config_source = (PROJECT_ROOT / "python" / "config.py").read_text(
        encoding="utf-8"
    )
    assert 'PROJECT_ROOT / "models"' in config_source
    assert "models/candidates" not in APP_SOURCE
    assert "MODEL_DIR / \"delivery_delay_model.pkl\"" in APP_SOURCE
    assert "cal_df" not in APP_SOURCE
    assert "Actual vs Predicted Calibration" not in APP_SOURCE
    assert "No synthetic diagnostic points" in APP_SOURCE
    assert "candidate metrics" in APP_SOURCE
