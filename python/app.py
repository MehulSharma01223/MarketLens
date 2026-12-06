"""
MarketLens: Power BI / Tableau Style E-Commerce Executive Dashboard
Includes 6 Dedicated Navigation Pages, Global Filters, Top KPI Strip,
Revenue Trends, RFM Segmentation, Delivery Analytics, and ML Prediction Lab.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sqlalchemy import text

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config import API_BASE_URL, API_TIMEOUT, MODEL_DIR, MODEL_VERSION
from db_connection import get_db_engine
from artifact_cache import load_cached_sentiment_artifacts
from dashboard_analytics import (
    FILTERED_ITEMS_CTE,
    calculate_rfm_segments,
    dashboard_filter_params,
    normalize_date_range,
    prepare_delivery_analytics,
    rank_top_n,
    summarize_delivery_by_group,
    summarize_customer_analytics,
)
from feature_engineering import (
    DAY_OF_WEEK_LABELS,
    FEATURE_COLUMNS,
    build_delay_feature_frame,
    validate_model_feature_compatibility,
)

DOW_OPTIONS = DAY_OF_WEEK_LABELS

st.set_page_config(
    page_title="MarketLens — Power BI Style Executive Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_premium_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0B0F19;
            color: #F8FAFC !important;
        }
        
        h1, h2, h3, h4, h5, h6, p, span, label, div, .stMarkdown {
            color: #F8FAFC !important;
        }

        section[data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        .ml-topbar {
            background: rgba(30, 41, 59, 0.75);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 14px;
            padding: 18px 24px;
            margin-bottom: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        }
        
        .ml-kpi-card {
            background: rgba(30, 41, 59, 0.75);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 14px;
            padding: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            height: 100%;
            margin-bottom: 15px;
        }
        .ml-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #CBD5E1 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }
        .ml-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC !important;
            margin-bottom: 6px;
        }
        .ml-kpi-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 6px;
            background: rgba(16, 185, 129, 0.15);
            color: #34D399 !important;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        .ml-insight-box {
            background: rgba(15, 118, 110, 0.2);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(20, 184, 166, 0.3);
            border-left: 4px solid #14B8A6;
            border-radius: 10px;
            padding: 14px 18px;
            margin-top: 12px;
            margin-bottom: 18px;
            font-size: 0.88rem;
            color: #CCFBF1 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_chart(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#F8FAFC", size=12),
        title_font=dict(size=15, color="#F8FAFC", family="Inter, sans-serif"),
        margin=dict(l=16, r=16, t=44, b=16),
        xaxis=dict(showgrid=False, linecolor="rgba(255,255,255,0.1)", tickfont=dict(color="#CBD5E1")),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.1)", tickfont=dict(color="#CBD5E1")),
        hoverlabel=dict(bgcolor="#1E293B", font_size=12, font_color="#FFFFFF"),
    )
    return fig


inject_premium_css()


@st.cache_resource
def get_cached_engine():
    return get_db_engine()


@st.cache_data(ttl=600)
def fetch_filter_options() -> Dict[str, Any]:
    engine = get_cached_engine()
    with engine.connect() as conn:
        bounds = pd.read_sql_query(
            text(
                "SELECT MIN(order_purchase_timestamp::timestamp)::date AS min_d, "
                "MAX(order_purchase_timestamp::timestamp)::date AS max_d FROM orders"
            ),
            conn,
        )
        cust_states = pd.read_sql_query(
            text("SELECT DISTINCT customer_state FROM customers WHERE customer_state IS NOT NULL ORDER BY 1"),
            conn,
        )["customer_state"].tolist()
        sell_states = pd.read_sql_query(
            text("SELECT DISTINCT seller_state FROM sellers WHERE seller_state IS NOT NULL ORDER BY 1"),
            conn,
        )["seller_state"].tolist()
        statuses = pd.read_sql_query(
            text("SELECT DISTINCT order_status FROM orders WHERE order_status IS NOT NULL ORDER BY 1"),
            conn,
        )["order_status"].tolist()
        cats = pd.read_sql_query(
            text(
                """
                SELECT DISTINCT COALESCE(t.product_category_name_english, p.product_category_name, 'Uncategorized') AS cat
                FROM products p
                LEFT JOIN product_category_translation t ON p.product_category_name = t.product_category_name
                ORDER BY 1
                """
            ),
            conn,
        )["cat"].tolist()
    min_date = bounds["min_d"][0] if not bounds.empty else None
    max_date = bounds["max_d"][0] if not bounds.empty else None
    if pd.isna(min_date):
        min_date = None
    if pd.isna(max_date):
        max_date = None
    return {
        "min_date": min_date,
        "max_date": max_date,
        "cust_states": cust_states,
        "sell_states": sell_states,
        "statuses": statuses,
        "categories": cats,
    }


@st.cache_data(ttl=300)
def fetch_kpi_summary(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    kpi_query = f"""
    {FILTERED_ITEMS_CTE},
    order_totals AS (
        SELECT
            order_id,
            COUNT(*) AS item_count,
            SUM(price) AS sales_revenue,
            SUM(price + freight_value) AS order_value
        FROM filtered_items
        GROUP BY order_id
    )
    SELECT 
        COUNT(*) AS total_orders,
        COALESCE(SUM(item_count), 0) AS total_items,
        COALESCE(ROUND(SUM(sales_revenue)::NUMERIC, 2), 0) AS total_revenue,
        COALESCE(ROUND(AVG(order_value)::NUMERIC, 2), 0) AS avg_order_val
    FROM order_totals;
    """
    params = dashboard_filter_params(
        start_date, end_date, status, cust_state, sell_state, category
    )
    with engine.connect() as conn:
        return pd.read_sql_query(text(kpi_query), conn, params=params)


@st.cache_data(ttl=300)
def fetch_monthly_trends(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE}
    SELECT 
        TO_CHAR(DATE_TRUNC('month', purchase_timestamp), 'YYYY-MM') AS sales_month,
        ROUND(SUM(price)::NUMERIC, 2) AS monthly_revenue,
        COUNT(DISTINCT order_id) AS order_count
    FROM filtered_items
    GROUP BY 1
    ORDER BY sales_month;
    """
    params = dashboard_filter_params(
        start_date, end_date, status, cust_state, sell_state, category
    )
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn, params=params)


@st.cache_data(ttl=300)
def fetch_top_categories(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    cat_query = f"""
    {FILTERED_ITEMS_CTE}
    SELECT
        category_name,
        ROUND(SUM(price)::NUMERIC, 2) AS category_revenue
    FROM filtered_items
    GROUP BY category_name
    ORDER BY category_revenue DESC, category_name
    LIMIT 10;
    """
    with engine.connect() as conn:
        df = pd.read_sql_query(
            text(cat_query),
            conn,
            params=dashboard_filter_params(
                start_date, end_date, status, cust_state, sell_state, category
            ),
        )
    df = rank_top_n(df, "category_revenue", 10)
    if not df.empty:
        df["category_name"] = (
            df["category_name"].fillna("Uncategorized").str.replace("_", " ").str.title()
        )
    return df


@st.cache_data(ttl=300)
def fetch_rfm_segments(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    engine = get_cached_engine()
    rfm_query = f"""
    {FILTERED_ITEMS_CTE},
    filtered_order_totals AS (
        SELECT
            order_id,
            customer_unique_id,
            MAX(purchase_timestamp) AS purchase_timestamp,
            SUM(price) AS order_revenue
        FROM filtered_items
        GROUP BY order_id, customer_unique_id
    ),
    customer_rfm_raw AS (
        SELECT
            customer_unique_id,
            MAX(purchase_timestamp) AS last_purchase_timestamp,
            COUNT(*) AS frequency,
            SUM(order_revenue) AS monetary_value
        FROM filtered_order_totals
        GROUP BY customer_unique_id
    )
    SELECT
        customer_unique_id,
        last_purchase_timestamp,
        (SELECT MAX(purchase_timestamp)::date + INTERVAL '1 day'
         FROM filtered_items) AS snapshot_date,
        frequency,
        monetary_value
    FROM customer_rfm_raw
    ORDER BY customer_unique_id;
    """
    params = dashboard_filter_params(
        start_date, end_date, status, cust_state, sell_state, category
    )
    with engine.connect() as conn:
        customer_metrics = pd.read_sql_query(text(rfm_query), conn, params=params)
    if customer_metrics.empty:
        empty_segments = pd.DataFrame(
            columns=["segment", "customer_count", "total_segment_revenue"]
        )
        return empty_segments, {
            "total_customers": 0,
            "repeat_customers": 0,
            "repeat_customer_rate": 0.0,
            "average_purchase_frequency": 0.0,
            "snapshot_date": None,
        }

    snapshot_date = pd.to_datetime(customer_metrics["snapshot_date"].iloc[0])
    customer_metrics["snapshot_date"] = snapshot_date
    scored = calculate_rfm_segments(customer_metrics)
    return summarize_customer_analytics(scored)


@st.cache_data(ttl=300)
def fetch_top_sellers(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE}
    SELECT
        seller_id,
        seller_state,
        ROUND(SUM(price)::NUMERIC, 2) AS sales_revenue,
        COUNT(DISTINCT order_id) AS order_count,
        COUNT(*) AS item_count
    FROM filtered_items
    GROUP BY seller_id, seller_state
    ORDER BY sales_revenue DESC, seller_id
    LIMIT 10;
    """
    with engine.connect() as conn:
        df = pd.read_sql_query(
            text(query),
            conn,
            params=dashboard_filter_params(
                start_date, end_date, status, cust_state, sell_state, category
            ),
        )
    return rank_top_n(df, "sales_revenue", 10)


@st.cache_data(ttl=300)
def fetch_top_products(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE}
    SELECT
        product_id,
        category_name,
        ROUND(SUM(price)::NUMERIC, 2) AS sales_revenue,
        COUNT(DISTINCT order_id) AS order_count,
        COUNT(*) AS item_count
    FROM filtered_items
    GROUP BY product_id, category_name
    ORDER BY sales_revenue DESC, product_id
    LIMIT 10;
    """
    with engine.connect() as conn:
        df = pd.read_sql_query(
            text(query),
            conn,
            params=dashboard_filter_params(
                start_date, end_date, status, cust_state, sell_state, category
            ),
        )
    return rank_top_n(df, "sales_revenue", 10)


@st.cache_data(ttl=300)
def fetch_customer_state_distribution(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE},
    latest_customer_state AS (
        SELECT DISTINCT ON (customer_unique_id)
            customer_unique_id,
            COALESCE(customer_state, 'Unknown') AS customer_state
        FROM filtered_items
        ORDER BY customer_unique_id, purchase_timestamp DESC, order_id DESC
    )
    SELECT customer_state, COUNT(*) AS customer_count
    FROM latest_customer_state
    GROUP BY customer_state
    ORDER BY customer_count DESC, customer_state;
    """
    with engine.connect() as conn:
        return pd.read_sql_query(
            text(query),
            conn,
            params=dashboard_filter_params(
                start_date, end_date, status, cust_state, sell_state, category
            ),
        )


@st.cache_data(ttl=300)
def fetch_payment_analysis(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE},
    filtered_order_ids AS (
        SELECT DISTINCT order_id FROM filtered_items
    )
    SELECT
        p.payment_type,
        ROUND(SUM(p.payment_value)::NUMERIC, 2) AS payment_value,
        COUNT(DISTINCT p.order_id) AS order_count,
        COUNT(*) AS payment_records
    FROM order_payments p
    JOIN filtered_order_ids f ON p.order_id = f.order_id
    GROUP BY p.payment_type
    ORDER BY payment_value DESC, p.payment_type;
    """
    with engine.connect() as conn:
        return pd.read_sql_query(
            text(query),
            conn,
            params=dashboard_filter_params(
                start_date, end_date, status, cust_state, sell_state, category
            ),
        )


@st.cache_data(ttl=300)
def fetch_review_sentiment_distribution(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE},
    filtered_order_ids AS (
        SELECT DISTINCT order_id FROM filtered_items
    )
    SELECT
        CASE
            WHEN r.review_score <= 2 THEN 'Negative'
            WHEN r.review_score = 3 THEN 'Neutral'
            WHEN r.review_score >= 4 THEN 'Positive'
        END AS sentiment,
        COUNT(DISTINCT r.review_id) AS review_count
    FROM order_reviews r
    JOIN filtered_order_ids f ON r.order_id = f.order_id
    WHERE r.review_score BETWEEN 1 AND 5
    GROUP BY 1
    ORDER BY 1;
    """
    with engine.connect() as conn:
        return pd.read_sql_query(
            text(query),
            conn,
            params=dashboard_filter_params(
                start_date, end_date, status, cust_state, sell_state, category
            ),
        )


@st.cache_data(ttl=300)
def fetch_delivery_analytics(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE}
    SELECT DISTINCT
        order_id,
        order_status,
        COALESCE(customer_state, 'Unknown') AS customer_state,
        purchase_timestamp,
        delivered_timestamp,
        estimated_delivery_timestamp
    FROM filtered_items
    ORDER BY order_id;
    """
    params = dashboard_filter_params(
        start_date, end_date, status, cust_state, sell_state, category
    )
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn, params=params)


@st.cache_data(ttl=300)
def fetch_delivery_by_category(
    start_date: str, end_date: str, status: str, cust_state: str, sell_state: str, category: str
) -> pd.DataFrame:
    engine = get_cached_engine()
    query = f"""
    {FILTERED_ITEMS_CTE}
    SELECT DISTINCT
        order_id,
        category_name,
        purchase_timestamp,
        delivered_timestamp,
        estimated_delivery_timestamp
    FROM filtered_items
    ORDER BY category_name, order_id;
    """
    with engine.connect() as conn:
        return pd.read_sql_query(
            text(query),
            conn,
            params=dashboard_filter_params(
                start_date, end_date, status, cust_state, sell_state, category
            ),
        )


@st.cache_resource
def load_local_artifacts():
    model = joblib.load(MODEL_DIR / "delivery_delay_model.pkl")
    validate_model_feature_compatibility(model)
    le_cust = joblib.load(MODEL_DIR / "le_customer_state.pkl")
    le_sell = joblib.load(MODEL_DIR / "le_seller_state.pkl")
    meta_path = MODEL_DIR / "model_metadata.json"
    metadata = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return model, le_cust, le_sell, metadata


def load_sentiment_artifacts():
    return load_cached_sentiment_artifacts(
        MODEL_DIR / "sentiment_model.pkl",
        MODEL_DIR / "tfidf_vectorizer.pkl",
    )


def check_api_health() -> Tuple[bool, Dict[str, Any]]:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=API_TIMEOUT)
        if resp.status_code == 200:
            return True, resp.json()
    except requests.RequestException:
        pass
    return False, {}


# --- Sidebar Navigation & Global Filters ---
opts = fetch_filter_options()

with st.sidebar:
    st.markdown("### MarketLens")
    st.caption("Power BI Style Executive BI")
    nav_page = st.radio(
        "Navigation",
        [
            "1. Executive Overview",
            "2. Revenue & Products",
            "3. Customer Analytics",
            "4. Delivery Analytics",
            "5. ML Prediction Lab",
            "6. PowerBI Executive Report",
        ],
        index=0,
    )
    st.divider()
    st.markdown("#### Global Data Filters")
    if opts["min_date"] is not None and opts["max_date"] is not None:
        date_range = st.date_input(
            "Purchase Date Range",
            value=(opts["min_date"], opts["max_date"]),
            min_value=opts["min_date"],
            max_value=opts["max_date"],
        )
        sel_start, sel_end = normalize_date_range(
            date_range, opts["min_date"], opts["max_date"]
        )
    else:
        st.caption("Purchase date filter unavailable: no order dates were found.")
        sel_start, sel_end = None, None

    status_list = ["All"] + [value for value in opts["statuses"] if value != "All"]
    default_status_idx = status_list.index("delivered") if "delivered" in status_list else 0
    sel_status = st.selectbox("Order Status", status_list, index=default_status_idx)
    sel_cust_state = st.selectbox(
        "Customer State", ["All"] + [value for value in opts["cust_states"] if value]
    )
    sel_sell_state = st.selectbox(
        "Seller State", ["All"] + [value for value in opts["sell_states"] if value]
    )
    
    category_list = ["All"] + [
        value for value in opts["categories"] if value and value != "All"
    ]
    sel_category = st.selectbox("Product / Furniture Category", category_list, index=0)

filter_args = (
    sel_start,
    sel_end,
    sel_status,
    sel_cust_state,
    sel_sell_state,
    sel_category,
)

# --- Top Executive Header ---
st.markdown(
    f"""
    <div class="ml-topbar">
        <div>
            <h2 style="margin:0; font-size:1.35rem; color:#F8FAFC !important;">{nav_page}</h2>
            <p style="margin:2px 0 0 0; font-size:0.84rem; color:#E2E8F0 !important;">
                Period: <b>{sel_start}</b> to <b>{sel_end}</b> &nbsp;|&nbsp;
                Status: <b>{sel_status}</b> &nbsp;|&nbsp;
                Category: <b>{sel_category}</b> &nbsp;|&nbsp;
                Currency: <b>BRL (R$)</b>
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_kpi_row(kpi_df: pd.DataFrame) -> None:
    c1, c2, c3, c4 = st.columns(4)
    order_label = (
        "Delivered Orders" if sel_status == "delivered" else "Filtered Orders"
    )
    cards = [
        (order_label, f"{int(kpi_df['total_orders'][0]):,}", f"Status: {sel_status}"),
        ("Filtered Items", f"{int(kpi_df['total_items'][0]):,}", "Order-item rows"),
        (
            "Item Sales Revenue",
            f"R$ {float(kpi_df['total_revenue'][0]):,.2f}",
            "Item price; excludes freight",
        ),
        (
            "Average Order Value (AOV)",
            f"R$ {float(kpi_df['avg_order_val'][0]):,.2f}",
            "Mean filtered order price + freight",
        ),
    ]
    for col, (label, val, badge) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f"""
                <div class="ml-kpi-card">
                    <div class="ml-kpi-label">{label}</div>
                    <div class="ml-kpi-value">{val}</div>
                    <span class="ml-kpi-badge">{badge}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =====================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# =====================================================================
if nav_page == "1. Executive Overview":
    kpi_df = fetch_kpi_summary(*filter_args)
    render_kpi_row(kpi_df)
    st.caption(
        "Revenue sums item prices and excludes freight. AOV is the mean of "
        "price plus freight aggregated once per filtered order. Purchase dates "
        "are inclusive calendar dates from the database's timezone-naive timestamps."
    )
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    trends_df = fetch_monthly_trends(*filter_args)

    if trends_df.empty:
        st.info("No orders match the selected filter combination.")
    else:
        col_rev, col_vol = st.columns(2)
        with col_rev:
            fig_rev = px.line(
                trends_df,
                x="sales_month",
                y="monthly_revenue",
                markers=True,
                line_shape="spline",
                title=f"Monthly Item Sales (Spline) — {sel_category}",
                labels={
                    "sales_month": "Month",
                    "monthly_revenue": "Item Sales (R$; excludes freight)",
                },
            )
            fig_rev.update_traces(
                line_color="#38BDF8",
                line_width=3,
                marker=dict(size=6, color="#14B8A6"),
                hovertemplate="<b>%{x}</b><br>Revenue: R$ %{y:,.2f}<extra></extra>",
            )
            st.plotly_chart(style_plotly_chart(fig_rev, height=380), height=380)

        with col_vol:
            fig_vol = px.bar(
                trends_df,
                x="sales_month",
                y="order_count",
                title=f"Monthly Order Volume — {sel_category}",
                labels={"sales_month": "Month", "order_count": "Order Count"},
                color_discrete_sequence=["#14B8A6"],
            )
            fig_vol.update_traces(
                hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>"
            )
            st.plotly_chart(style_plotly_chart(fig_vol, height=380), height=380)

        peak_rev_row = trends_df.loc[trends_df["monthly_revenue"].idxmax()]
        peak_ord_row = trends_df.loc[trends_df["order_count"].idxmax()]
        st.markdown(
            f"""
            <div class="ml-insight-box">
                <b>Executive Insight ({sel_category}):</b> Peak monthly revenue occurred in <b>{peak_rev_row['sales_month']}</b>
                generating <b>R$ {peak_rev_row['monthly_revenue']:,.2f}</b>, while highest order volume reached
                <b>{int(peak_ord_row['order_count']):,} orders</b> in <b>{peak_ord_row['sales_month']}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

# =====================================================================
# PAGE 2: REVENUE & PRODUCTS
# =====================================================================
elif nav_page == "2. Revenue & Products":
    trends_df = fetch_monthly_trends(*filter_args)
    if trends_df.empty:
        st.info("No sales records match the selected filter combination.")
    else:
        trend_col, volume_col = st.columns(2, gap="large")
        with trend_col:
            fig_rev = px.line(
                trends_df,
                x="sales_month",
                y="monthly_revenue",
                markers=True,
                title="Monthly Item Sales (R$; excludes freight)",
            )
            st.plotly_chart(style_plotly_chart(fig_rev, height=360), height=360)
        with volume_col:
            fig_volume = px.bar(
                trends_df,
                x="sales_month",
                y="order_count",
                title="Monthly Filtered Order Volume",
                labels={"order_count": "Distinct Orders"},
                color_discrete_sequence=["#14B8A6"],
            )
            st.plotly_chart(style_plotly_chart(fig_volume, height=360), height=360)

    cat_df = fetch_top_categories(*filter_args)
    if cat_df.empty:
        st.info("No categories match the selected filter combination.")
    else:
        fig_cat = px.bar(
            cat_df,
            x="category_revenue",
            y="category_name",
            orientation="h",
            title="Top 10 Filtered Categories by Item Sales (R$)",
            labels={
                "category_revenue": "Item Sales (R$; excludes freight)",
                "category_name": "Category",
            },
            color="category_revenue",
            color_continuous_scale="Teal",
        )
        fig_cat.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
        st.plotly_chart(style_plotly_chart(fig_cat, height=450), height=450)

    seller_df = fetch_top_sellers(*filter_args)
    product_df = fetch_top_products(*filter_args)
    seller_col, product_col = st.columns(2, gap="large")
    with seller_col:
        st.markdown("#### Top Sellers by Filtered Item Sales")
        if seller_df.empty:
            st.info("No sellers match the selected filters.")
        else:
            fig_seller = px.bar(
                seller_df,
                x="sales_revenue",
                y="seller_id",
                orientation="h",
                color="sales_revenue",
                color_continuous_scale="Teal",
                hover_data=["seller_state", "order_count", "item_count"],
                labels={"sales_revenue": "Item Sales (R$; excludes freight)"},
            )
            fig_seller.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_plotly_chart(fig_seller, height=380), height=380)
    with product_col:
        st.markdown("#### Top Products by Filtered Item Sales")
        if product_df.empty:
            st.info("No products match the selected filters.")
        else:
            fig_product = px.bar(
                product_df,
                x="sales_revenue",
                y="product_id",
                orientation="h",
                color="sales_revenue",
                color_continuous_scale="Teal",
                hover_data=["category_name", "order_count", "item_count"],
                labels={"sales_revenue": "Item Sales (R$; excludes freight)"},
            )
            fig_product.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_plotly_chart(fig_product, height=380), height=380)
    payment_df = fetch_payment_analysis(*filter_args)
    if payment_df.empty:
        st.info("No payment records match the selected order filters.")
    else:
        fig_payment = px.bar(
            payment_df,
            x="payment_type",
            y="payment_value",
            color="payment_type",
            title="Payment Type Mix for Matching Orders",
            labels={
                "payment_type": "Payment Type",
                "payment_value": "Full Order Payment Value (R$)",
            },
            hover_data=["order_count", "payment_records"],
        )
        st.plotly_chart(style_plotly_chart(fig_payment, height=360), height=360)
    st.caption(
        "Payment amounts are full order-level payments for orders matching the "
        "selected filters. They are not allocated to a selected product category."
    )

# =====================================================================
# PAGE 3: CUSTOMER ANALYTICS
# =====================================================================
elif nav_page == "3. Customer Analytics":
    rfm_df, customer_summary = fetch_rfm_segments(*filter_args)
    customer_columns = st.columns(4)
    customer_cards = [
        ("Unique Customers", customer_summary["total_customers"], "Filtered orders"),
        ("Repeat Customers", customer_summary["repeat_customers"], "2+ distinct orders"),
        (
            "Repeat Customer Rate",
            f"{customer_summary['repeat_customer_rate']:.1%}",
            "Repeat / unique customers",
        ),
        (
            "Avg. Purchase Frequency",
            f"{customer_summary['average_purchase_frequency']:.2f}",
            "Distinct orders per customer",
        ),
    ]
    for column, (label, value, note) in zip(customer_columns, customer_cards):
        display_value = (
            f"{value:,}" if isinstance(value, (int, float)) else str(value)
        )
        with column:
            st.markdown(
                f"""
                <div class="ml-kpi-card">
                    <div class="ml-kpi-label">{label}</div>
                    <div class="ml-kpi-value">{display_value}</div>
                    <span class="ml-kpi-badge">{note}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption(
        f"RFM monetary value sums item prices (freight excluded). Recency uses "
        f"one day after the latest filtered purchase date "
        f"({customer_summary['snapshot_date'] or 'no data'})."
    )
    if rfm_df.empty:
        st.info("No customers match the selected filter combination.")
    else:
        fig_rfm = px.bar(
            rfm_df,
            x="segment",
            y="customer_count",
            title="RFM Customer Segmentation Breakdown",
            labels={"segment": "RFM Segment", "customer_count": "Unique Customers"},
            color="customer_count",
            color_continuous_scale="Tealgrn",
            hover_data=["total_segment_revenue"],
        )
        st.plotly_chart(style_plotly_chart(fig_rfm, height=420), height=420)
        st.dataframe(
            rfm_df.rename(
                columns={
                    "segment": "RFM Segment",
                    "customer_count": "Unique Customers",
                    "total_segment_revenue": "Item Sales (R$; excludes freight)",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )

    state_df = fetch_customer_state_distribution(*filter_args)
    if not state_df.empty:
        fig_states = px.bar(
            state_df,
            x="customer_state",
            y="customer_count",
            title="Unique Customers by Latest Filtered Order State",
            labels={
                "customer_state": "Customer State",
                "customer_count": "Unique Customers",
            },
            color="customer_count",
            color_continuous_scale="Teal",
        )
        st.plotly_chart(style_plotly_chart(fig_states, height=360), height=360)

    sentiment_df = fetch_review_sentiment_distribution(*filter_args)
    if sentiment_df.empty:
        st.info("No scored reviews match the selected filter combination.")
    else:
        sentiment_counts = (
            sentiment_df.set_index("sentiment")["review_count"]
            .reindex(["Negative", "Neutral", "Positive"], fill_value=0)
            .rename_axis("Sentiment")
            .reset_index(name="Review Count")
        )
        fig_sentiment = px.bar(
            sentiment_counts,
            x="Sentiment",
            y="Review Count",
            color="Sentiment",
            color_discrete_map={
                "Negative": "#F87171",
                "Neutral": "#FBBF24",
                "Positive": "#34D399",
            },
            title="Review-Score Sentiment Distribution",
        )
        st.plotly_chart(style_plotly_chart(fig_sentiment, height=340), height=340)
        st.caption(
            "Labels are derived from review scores (1–2 Negative, 3 Neutral, "
            "4–5 Positive), not sentiment-model predictions. Counts include scored "
            "reviews even when review text is missing."
        )

# =====================================================================
# PAGE 4: DELIVERY ANALYTICS
# =====================================================================
elif nav_page == "4. Delivery Analytics":
    delivery_records = fetch_delivery_analytics(*filter_args)
    deliv_df, excluded_delivery_count = prepare_delivery_analytics(delivery_records)
    if excluded_delivery_count:
        st.caption(
            f"Excluded {excluded_delivery_count:,} selected orders with missing "
            "or invalid delivery dates (including delivery before purchase)."
        )
    if deliv_df.empty:
        st.info("No valid delivered records match the selected filter combination.")
    else:
        d_col1, d_col2 = st.columns(2, gap="large")
        with d_col1:
            fig_hist = px.histogram(
                deliv_df,
                x="delivery_days",
                nbins=30,
                title="Delivery Duration Histogram (Days)",
                labels={
                    "delivery_days": "Delivery Time (Days)",
                    "count": "Distinct Orders",
                },
                color_discrete_sequence=["#38BDF8"],
            )
            st.plotly_chart(style_plotly_chart(fig_hist, height=380), height=380)

        with d_col2:
            status_counts = (
                deliv_df["delivery_status"]
                .value_counts()
                .reindex(["Early", "On Time", "Late"], fill_value=0)
                .rename_axis("Delivery Status")
                .reset_index(name="Count")
            )
            fig_pie = px.pie(
                status_counts,
                names="Delivery Status",
                values="Count",
                title="Early / On-Time / Late Deliveries",
                color="Delivery Status",
                color_discrete_map={
                    "Early": "#38BDF8",
                    "On Time": "#34D399",
                    "Late": "#F87171",
                },
                hole=0.4,
            )
            st.plotly_chart(style_plotly_chart(fig_pie, height=380), height=380)
        st.caption(
            f"Both charts use the same {len(deliv_df):,} valid delivered orders. "
            "Early means actual delivery before the estimate; On Time means equal "
            "timestamps; Late means after the estimate. The histogram includes "
            "all valid durations, including those above 45 days."
        )
        state_performance = summarize_delivery_by_group(
            deliv_df, "customer_state"
        )
        category_records = fetch_delivery_by_category(*filter_args)
        category_records, _ = prepare_delivery_analytics(category_records)
        category_performance = summarize_delivery_by_group(
            category_records, "category_name"
        ).head(10)
        state_col, category_col = st.columns(2, gap="large")
        with state_col:
            fig_state = px.bar(
                state_performance,
                x="late_rate",
                y="customer_state",
                orientation="h",
                color="late_rate",
                color_continuous_scale="Teal",
                hover_data=["order_count", "average_delivery_days"],
                title="Late Delivery Rate by Customer State",
                labels={
                    "late_rate": "Late Orders / Valid Orders",
                    "customer_state": "Customer State",
                    "average_delivery_days": "Average Delivery Days",
                },
            )
            fig_state.update_xaxes(tickformat=".0%")
            st.plotly_chart(style_plotly_chart(fig_state, height=380), height=380)
        with category_col:
            if category_performance.empty:
                st.info("No category-level delivery records match the filters.")
            else:
                fig_category = px.bar(
                    category_performance,
                    x="late_rate",
                    y="category_name",
                    orientation="h",
                    color="late_rate",
                    color_continuous_scale="Teal",
                    hover_data=["order_count", "average_delivery_days"],
                    title="Late Delivery Rate by Product Category",
                    labels={
                        "late_rate": "Late Orders / Valid Orders",
                        "category_name": "Category",
                        "average_delivery_days": "Average Delivery Days",
                    },
                )
                fig_category.update_layout(yaxis=dict(autorange="reversed"))
                fig_category.update_xaxes(tickformat=".0%")
                st.plotly_chart(
                    style_plotly_chart(fig_category, height=380), height=380
                )

# =====================================================================
# PAGE 5: ML PREDICTION LAB (Delivery Delay + Sentiment Analysis)
# =====================================================================
elif nav_page == "5. ML Prediction Lab":
    ml_tab = st.radio("Select Prediction Model", ["Delivery Delay Prediction", "Customer Review Sentiment Analysis"], horizontal=True)
    
    if ml_tab == "Delivery Delay Prediction":
        api_online, health_info = check_api_health()
        if api_online:
            st.caption(f"Connected to Flask REST API at `{API_BASE_URL}` (Model v{health_info.get('model_version', MODEL_VERSION)})")
        else:
            st.caption(f"Flask REST API (`{API_BASE_URL}`) offline — running in Local Model Fallback Mode.")

        try:
            model, le_cust, le_sell, metadata = load_local_artifacts()

            if metadata and "metrics" in metadata:
                metrics = metadata["metrics"]
                st.markdown("### Historical Production Model Evaluation")
                st.caption(
                    "These are the production model's saved historical holdout "
                    "metrics from a row-wise split. They are not candidate metrics "
                    "and are not directly comparable with order-grouped evaluations."
                )
                
                m1, m2, m3 = st.columns(3)
                with m1:
                    st.markdown(f'<div class="ml-kpi-card"><div class="ml-kpi-label">Historical ROC-AUC</div><div class="ml-kpi-value">{metrics["roc_auc"]:.4f}</div></div>', unsafe_allow_html=True)
                with m2:
                    st.markdown(f'<div class="ml-kpi-card"><div class="ml-kpi-label">Historical Accuracy</div><div class="ml-kpi-value">{metrics["accuracy"] * 100:.1f}%</div></div>', unsafe_allow_html=True)
                with m3:
                    st.markdown(f'<div class="ml-kpi-card"><div class="ml-kpi-label">Historical On-Time F1</div><div class="ml-kpi-value">{metrics["on_time_f1"]:.4f}</div></div>', unsafe_allow_html=True)
                
                m4, _, _ = st.columns(3)
                with m4:
                    st.markdown(f'<div class="ml-kpi-card"><div class="ml-kpi-label">Test Records</div><div class="ml-kpi-value">{metadata.get("test_records", 0):,}</div></div>', unsafe_allow_html=True)

            st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
            st.markdown("### Order Specification & Risk Prediction")
            
            r1_c1, r1_c2, r1_c3 = st.columns(3)
            with r1_c1:
                p_price = st.number_input("Product Price (R$)", min_value=1.0, max_value=5000.0, value=120.0)
            with r1_c2:
                p_freight = st.number_input("Freight / Shipping (R$)", min_value=0.0, max_value=500.0, value=25.0)
            with r1_c3:
                p_weight = st.number_input("Product Weight (grams)", min_value=10.0, max_value=30000.0, value=1200.0)

            r2_c1, r2_c2, r2_c3 = st.columns(3)
            with r2_c1:
                p_len = st.number_input("Length (cm)", min_value=1.0, max_value=200.0, value=35.0)
            with r2_c2:
                p_height = st.number_input("Height (cm)", min_value=1.0, max_value=200.0, value=15.0)
            with r2_c3:
                p_width = st.number_input("Width (cm)", min_value=1.0, max_value=200.0, value=25.0)

            cust_classes = [str(x) for x in le_cust.classes_]
            sell_classes = [str(x) for x in le_sell.classes_]
            default_cust = cust_classes.index("SP") if "SP" in cust_classes else 0
            default_sell = sell_classes.index("SP") if "SP" in sell_classes else 0

            r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4)
            with r3_c1:
                cust_st = st.selectbox("Customer State", cust_classes, index=default_cust)
            with r3_c2:
                sell_st = st.selectbox("Seller State", sell_classes, index=default_sell)
            with r3_c3:
                p_month = st.selectbox("Purchase Month", options=list(range(1, 13)), index=5)
            with r3_c4:
                p_dow = st.selectbox(
                    "Purchase Day of Week",
                    options=list(DOW_OPTIONS.keys()),
                    format_func=lambda x: DOW_OPTIONS[x],
                    index=2,
                )

            predict_btn = st.button("Evaluate Delay Risk", type="primary", use_container_width=True)

            payload = {
                "price": float(p_price),
                "freight_value": float(p_freight),
                "product_weight_g": float(p_weight),
                "product_length_cm": float(p_len),
                "product_height_cm": float(p_height),
                "product_width_cm": float(p_width),
                "customer_state": str(cust_st),
                "seller_state": str(sell_st),
                "purchase_month": int(p_month),
                "purchase_dow": int(p_dow),
            }

            used_api = False
            prediction = None
            probability = None
            interpretation = ""

            if api_online:
                try:
                    resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=API_TIMEOUT)
                    if resp.status_code == 200:
                        res = resp.json()
                        prediction = res["prediction"]
                        probability = res["delay_probability"]
                        interpretation = res["interpretation"]
                        used_api = True
                except requests.RequestException:
                    used_api = False

            if not used_api:
                input_df = build_delay_feature_frame(pd.DataFrame([{
                    "price": p_price,
                    "freight_value": p_freight,
                    "product_weight_g": p_weight,
                    "product_length_cm": p_len,
                    "product_height_cm": p_height,
                    "product_width_cm": p_width,
                    "customer_state": cust_st,
                    "seller_state": sell_st,
                    "purchase_month": p_month,
                    "purchase_dow": p_dow,
                }]), le_cust, le_sell)
                prediction = int(model.predict(input_df)[0])
                class_values = list(model.classes_)
                if 1 not in class_values:
                    raise ValueError("The production model has no delayed class.")
                delayed_index = class_values.index(1)
                probability = float(
                    model.predict_proba(input_df)[0][delayed_index]
                )
                route_note = f"Cross-state shipment ({sell_st} -> {cust_st})" if cust_st != sell_st else f"Intra-state shipment ({cust_st})"
                interpretation = f"{route_note}, freight R$ {p_freight:.2f}, weight {p_weight:.0f}g."

            st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)
            
            source_badge = "Flask API" if used_api else "Local Fallback"
            prediction_label = "DELAYED" if prediction == 1 else "ON TIME"
            risk_label = (
                "High Risk"
                if probability >= 0.50
                else "Moderate Risk"
                if probability >= 0.30
                else "Low Risk"
            )
            result_message = (
                f"{risk_label} — Predicted {prediction_label} "
                f"(Delay model score: **{probability:.1%}** | "
                f"Source: `{source_badge}`)\n\n{interpretation}"
            )
            if risk_label == "High Risk":
                st.error(result_message)
            elif risk_label == "Moderate Risk":
                st.warning(result_message)
            else:
                st.success(result_message)
            st.caption(
                "The delay score is not a calibrated guarantee of delivery outcome."
            )

            st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
            st.markdown("### Model Diagnostics & Feature Analysis")

            sub_col1, sub_col2 = st.columns(2, gap="large")
            
            with sub_col1:
                st.markdown("##### Feature Importance")
                fi_df = (
                    pd.DataFrame(
                        {
                            "Feature": FEATURE_COLUMNS,
                            "Importance": model.feature_importances_,
                        }
                    )
                    .sort_values("Importance", ascending=False)
                    .head(6)
                )
                fig_fi = px.bar(
                    fi_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Teal",
                )
                fig_fi.update_layout(yaxis=dict(autorange="reversed"), height=360, showlegend=False)
                st.plotly_chart(style_plotly_chart(fig_fi, height=360), height=360)

            with sub_col2:
                st.markdown("##### Evaluation Limitations")
                st.info(
                    "A production ROC curve, confusion matrix, and calibration "
                    "plot are unavailable because the production holdout predictions "
                    "and labels were not persisted. No synthetic diagnostic points "
                    "are displayed."
                )

        except Exception as e:
            st.warning(f"ML model artifacts could not be loaded: {e}")

    elif ml_tab == "Customer Review Sentiment Analysis":
        st.markdown("### Customer Review Sentiment Predictor")
        st.caption("Type or paste an e-commerce review comment below to analyze customer sentiment in real-time.")
        st.caption(
            "Production aggregate and per-class evaluation metrics are unavailable; "
            "candidate evaluation reports are not presented as production performance."
        )

        try:
            sent_model, vectorizer = load_sentiment_artifacts()
            
            review_text = st.text_area("Review Comment Message", value="The product arrived on time and the quality is excellent. Very satisfied!", height=120)
            
            if st.button("Analyze Sentiment", type="primary"):
                if review_text.strip():
                    vec_text = vectorizer.transform([review_text])
                    sentiment_pred = sent_model.predict(vec_text)[0]
                    sentiment_proba = sent_model.predict_proba(vec_text)[0]
                    classes = list(sent_model.classes_)
                    proba_dict = dict(zip(classes, sentiment_proba))
                    st.caption(
                        "Class probabilities are model scores, not calibrated "
                        "guarantees of sentiment correctness."
                    )

                    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                    
                    if sentiment_pred == "Positive":
                        st.success(f"Predicted Sentiment: **POSITIVE** (Model score: {proba_dict.get('Positive', 0):.1%})")
                    elif sentiment_pred == "Neutral":
                        st.warning(f"Predicted Sentiment: **NEUTRAL** (Model score: {proba_dict.get('Neutral', 0):.1%})")
                    else:
                        st.error(f"Predicted Sentiment: **NEGATIVE** (Model score: {proba_dict.get('Negative', 0):.1%})")

                    st.markdown("#### Class Probabilities Breakdown")
                    prob_df = pd.DataFrame({
                        "Sentiment": list(proba_dict.keys()),
                        "Probability": list(proba_dict.values())
                    })
                    fig_prob = px.bar(
                        prob_df,
                        x="Sentiment",
                        y="Probability",
                        color="Sentiment",
                        color_discrete_map={"Positive": "#34D399", "Neutral": "#FBBF24", "Negative": "#F87171"},
                        title="Sentiment Prediction Probabilities"
                    )
                    st.plotly_chart(style_plotly_chart(fig_prob, height=320), height=320)
                else:
                    st.warning("Please enter a valid review text.")
                    
        except Exception as e:
            st.warning(
                "Sentiment artifacts are missing or incompatible in the configured "
                f"model directory. Error: {e}"
            )

# =====================================================================
# PAGE 6: POWERBI EXECUTIVE REPORT
# =====================================================================
elif nav_page == "6. PowerBI Executive Report":
    kpi_df = fetch_kpi_summary(*filter_args)
    render_kpi_row(kpi_df)
    st.caption(
        "Revenue is item price excluding freight; AOV is price plus freight "
        "aggregated once per filtered order. All report queries use the selected "
        "purchase date, status, customer state, seller state, and category."
    )
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    
    col_p1, col_p2 = st.columns(2, gap="large")
    with col_p1:
        trends_df = fetch_monthly_trends(*filter_args)
        if trends_df.empty:
            st.info("No monthly sales records match the selected filters.")
        else:
            fig_rev = px.line(
                trends_df,
                x="sales_month",
                y="monthly_revenue",
                markers=True,
                line_shape="spline",
                title=f"Monthly Item Sales (R$; excludes freight) — {sel_category}",
            )
            st.plotly_chart(style_plotly_chart(fig_rev, height=380), height=380)
        
    with col_p2:
        rfm_df, _ = fetch_rfm_segments(*filter_args)
        if rfm_df.empty:
            st.info("No RFM customers match the selected filters.")
        else:
            fig_rfm = px.bar(
                rfm_df,
                x="segment",
                y="customer_count",
                title="RFM Customer Segmentation Breakdown",
            )
            st.plotly_chart(style_plotly_chart(fig_rfm, height=380), height=380)
        
    col_p3, col_p4 = st.columns(2, gap="large")
    with col_p3:
        cat_df = fetch_top_categories(*filter_args)
        if cat_df.empty:
            st.info("No categories match the selected filters.")
        else:
            fig_cat = px.bar(
                cat_df,
                x="category_revenue",
                y="category_name",
                orientation="h",
                title="Top Filtered Categories by Item Sales (R$)",
            )
            fig_cat.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
            st.plotly_chart(style_plotly_chart(fig_cat, height=380), height=380)
        
    with col_p4:
        delivery_records = fetch_delivery_analytics(*filter_args)
        deliv_df, excluded_delivery_count = prepare_delivery_analytics(
            delivery_records
        )
        if not deliv_df.empty:
            status_counts = (
                deliv_df["delivery_status"]
                .value_counts()
                .reindex(["Early", "On Time", "Late"], fill_value=0)
                .rename_axis("Delivery Status")
                .reset_index(name="Count")
            )
            fig_pie = px.pie(
                status_counts,
                names="Delivery Status",
                values="Count",
                title="Early / On-Time / Late Orders",
                color="Delivery Status",
                color_discrete_map={
                    "Early": "#38BDF8",
                    "On Time": "#34D399",
                    "Late": "#F87171",
                },
                hole=0.4,
            )
            st.plotly_chart(style_plotly_chart(fig_pie, height=380), height=380)
            st.caption(
                f"Distribution covers {len(deliv_df):,} valid orders; "
                f"{excluded_delivery_count:,} orders with missing or invalid dates "
                "are excluded."
            )
        else:
            st.info("No valid delivery records match the selected filters.")