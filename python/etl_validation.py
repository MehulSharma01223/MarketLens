"""Read-only validation contracts for raw and cleaned MarketLens CSV datasets."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import pandas as pd


@dataclass(frozen=True)
class DatasetContract:
    name: str
    filename: str
    columns: tuple[str, ...]
    primary_key: tuple[str, ...] = ()
    numeric_columns: tuple[str, ...] = ()
    datetime_columns: tuple[str, ...] = ()
    required_columns: tuple[str, ...] = ()
    monitored_null_columns: tuple[str, ...] = ()
    range_rules: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    exclusive_min_columns: tuple[str, ...] = ()


RAW_DATASETS = (
    DatasetContract(
        "customers",
        "olist_customers_dataset.csv",
        (
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
        required_columns=(
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
        ),
    ),
    DatasetContract(
        "geolocation",
        "olist_geolocation_dataset.csv",
        (
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ),
        numeric_columns=("geolocation_lat", "geolocation_lng"),
        required_columns=("geolocation_zip_code_prefix",),
    ),
    DatasetContract(
        "order_items",
        "olist_order_items_dataset.csv",
        (
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ),
        numeric_columns=("order_item_id", "price", "freight_value"),
        datetime_columns=("shipping_limit_date",),
        required_columns=(
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "price",
            "freight_value",
        ),
        range_rules={"price": (0.0, None), "freight_value": (0.0, None)},
        exclusive_min_columns=("price",),
    ),
    DatasetContract(
        "order_payments",
        "olist_order_payments_dataset.csv",
        (
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
        numeric_columns=(
            "payment_sequential",
            "payment_installments",
            "payment_value",
        ),
        required_columns=(
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
        range_rules={"payment_value": (0.0, None)},
        exclusive_min_columns=("payment_value",),
    ),
    DatasetContract(
        "order_reviews",
        "olist_order_reviews_dataset.csv",
        (
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ),
        numeric_columns=("review_score",),
        datetime_columns=("review_creation_date", "review_answer_timestamp"),
        required_columns=(
            "review_id",
            "order_id",
            "review_score",
            "review_creation_date",
            "review_answer_timestamp",
        ),
        monitored_null_columns=("review_score",),
        range_rules={"review_score": (1.0, 5.0)},
    ),
    DatasetContract(
        "orders",
        "olist_orders_dataset.csv",
        (
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
        datetime_columns=(
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
        required_columns=(
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
        ),
        monitored_null_columns=(
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
    ),
    DatasetContract(
        "products",
        "olist_products_dataset.csv",
        (
            "product_id",
            "product_category_name",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
        numeric_columns=(
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
        required_columns=("product_id",),
        monitored_null_columns=(
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
    ),
    DatasetContract(
        "sellers",
        "olist_sellers_dataset.csv",
        (
            "seller_id",
            "seller_zip_code_prefix",
            "seller_city",
            "seller_state",
        ),
        required_columns=("seller_id", "seller_zip_code_prefix"),
    ),
    DatasetContract(
        "product_category_translation",
        "product_category_name_translation.csv",
        ("product_category_name", "product_category_name_english"),
        required_columns=("product_category_name",),
    ),
)

PROCESSED_DATASETS = (
    DatasetContract(
        "geolocation",
        "geolocation_cleaned.csv",
        (
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
            "geolocation_city",
            "geolocation_state",
        ),
        primary_key=("geolocation_zip_code_prefix",),
        numeric_columns=("geolocation_lat", "geolocation_lng"),
        required_columns=("geolocation_zip_code_prefix",),
    ),
    DatasetContract(
        "customers",
        "customers_cleaned.csv",
        (
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_city",
            "customer_state",
        ),
        primary_key=("customer_id",),
        required_columns=(
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
        ),
    ),
    DatasetContract(
        "sellers",
        "sellers_cleaned.csv",
        ("seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"),
        primary_key=("seller_id",),
        required_columns=("seller_id", "seller_zip_code_prefix"),
    ),
    DatasetContract(
        "product_category_translation",
        "category_translation_cleaned.csv",
        ("product_category_name", "product_category_name_english"),
        primary_key=("product_category_name",),
        required_columns=("product_category_name",),
    ),
    DatasetContract(
        "products",
        "products_cleaned.csv",
        (
            "product_id",
            "product_category_name",
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
        primary_key=("product_id",),
        numeric_columns=(
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
        required_columns=("product_id",),
        monitored_null_columns=(
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ),
    ),
    DatasetContract(
        "orders",
        "orders_cleaned.csv",
        (
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
        primary_key=("order_id",),
        datetime_columns=(
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
        required_columns=(
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
        ),
        monitored_null_columns=(
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ),
    ),
    DatasetContract(
        "order_items",
        "order_items_cleaned.csv",
        (
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ),
        primary_key=("order_id", "order_item_id"),
        numeric_columns=("order_item_id", "price", "freight_value"),
        datetime_columns=("shipping_limit_date",),
        required_columns=(
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "price",
            "freight_value",
        ),
        range_rules={"price": (0.0, None), "freight_value": (0.0, None)},
        exclusive_min_columns=("price",),
    ),
    DatasetContract(
        "order_payments",
        "payments_cleaned.csv",
        (
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
        primary_key=("order_id", "payment_sequential"),
        numeric_columns=(
            "payment_sequential",
            "payment_installments",
            "payment_value",
        ),
        required_columns=(
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ),
        range_rules={"payment_value": (0.0, None)},
        exclusive_min_columns=("payment_value",),
    ),
    DatasetContract(
        "order_reviews",
        "reviews_cleaned.csv",
        (
            "review_id",
            "order_id",
            "review_score",
            "review_comment_title",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ),
        primary_key=("review_id",),
        numeric_columns=("review_score",),
        datetime_columns=("review_creation_date", "review_answer_timestamp"),
        required_columns=(
            "review_id",
            "order_id",
            "review_score",
            "review_creation_date",
            "review_answer_timestamp",
        ),
        monitored_null_columns=("review_score",),
        range_rules={"review_score": (1.0, 5.0)},
    ),
)

VALIDATION_CHUNK_SIZE = 100_000


class DatasetValidationError(ValueError):
    """Raised when one or more dataset contracts fail validation."""

    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("; ".join(issues))


def validate_dataset_directory(
    directory: Path,
    contracts: tuple[DatasetContract, ...],
    *,
    check_primary_keys: bool,
    chunk_size: int = VALIDATION_CHUNK_SIZE,
) -> dict:
    """Validate headers, rows, key uniqueness, required values, and basic types."""
    directory = Path(directory)
    issues: list[str] = []
    dataset_results: dict[str, dict] = {}

    key_database = None
    try:
        key_database = tempfile.TemporaryDirectory(prefix="marketlens-keys-")
        key_connection = sqlite3.connect(
            str(Path(key_database.name) / "keys.sqlite")
        )
    except (OSError, sqlite3.Error) as error:
        if key_database is not None:
            key_database.cleanup()
        raise RuntimeError("Unable to create temporary validation storage.") from error

    with ExitStack() as stack:
        stack.enter_context(key_database)
        stack.callback(key_connection.close)
        key_connection.execute("PRAGMA journal_mode=OFF")
        key_connection.execute("PRAGMA synchronous=OFF")
        key_connection.execute(
            "CREATE TABLE seen_keys (dataset TEXT, key_value TEXT, "
            "PRIMARY KEY (dataset, key_value)) WITHOUT ROWID"
        )

        for contract in contracts:
            path = directory / contract.filename
            if not path.is_file():
                issues.append(f"{contract.filename}: required file is missing.")
                continue
            if path.stat().st_size == 0:
                issues.append(f"{contract.filename}: file is empty.")
                continue

            try:
                header = pd.read_csv(path, nrows=0)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError):
                issues.append(f"{contract.filename}: CSV header cannot be parsed.")
                continue

            columns = list(header.columns)
            if len(columns) != len(set(columns)):
                issues.append(f"{contract.filename}: duplicate column names found.")
                continue
            missing = sorted(set(contract.columns) - set(columns))
            unexpected = sorted(set(columns) - set(contract.columns))
            if missing or unexpected:
                issues.append(
                    f"{contract.filename}: column mismatch; "
                    f"missing={missing}, unexpected={unexpected}."
                )
                continue

            row_count = 0
            null_counts = {
                name: 0
                for name in sorted(
                    set(contract.required_columns)
                    | set(contract.monitored_null_columns)
                )
            }
            invalid_counts = {
                name: 0
                for name in set(contract.numeric_columns)
                | set(contract.datetime_columns)
            }
            range_violations = {name: 0 for name in contract.range_rules}
            duplicate_count = 0
            latest_order_date = None

            try:
                for chunk in pd.read_csv(
                    path, chunksize=chunk_size, low_memory=False
                ):
                    row_count += len(chunk)
                    for name in null_counts:
                        if name in chunk.columns:
                            values = chunk[name]
                            null_mask = values.isna()
                            if name in contract.required_columns:
                                null_mask = null_mask | (
                                    values.astype("string").str.strip().eq("").fillna(False)
                                )
                            null_counts[name] += int(null_mask.sum())

                    for name in contract.numeric_columns:
                        raw = chunk[name]
                        converted = pd.to_numeric(raw, errors="coerce")
                        invalid_counts[name] += int(
                            (raw.notna() & converted.isna()).sum()
                        )

                    for name in contract.datetime_columns:
                        raw = chunk[name]
                        converted = pd.to_datetime(raw, errors="coerce")
                        invalid_counts[name] += int(
                            (raw.notna() & converted.isna()).sum()
                        )

                    for name, (minimum, maximum) in contract.range_rules.items():
                        values = pd.to_numeric(chunk[name], errors="coerce")
                        invalid = values.isna()
                        if minimum is not None:
                            lower_bound = (
                                values.le(minimum)
                                if name in contract.exclusive_min_columns
                                else values.lt(minimum)
                            )
                            invalid = invalid | lower_bound
                        if maximum is not None:
                            invalid = invalid | values.gt(maximum)
                        range_violations[name] += int(invalid.sum())

                    if check_primary_keys and contract.primary_key:
                        key_rows = chunk.loc[:, contract.primary_key]
                        serialized = (
                            json.dumps(
                                [
                                    None if pd.isna(value) else str(value).strip()
                                    for value in row
                                ],
                                ensure_ascii=True,
                                separators=(",", ":"),
                            )
                            for row in key_rows.itertuples(index=False, name=None)
                        )
                        before = key_connection.total_changes
                        key_connection.executemany(
                            "INSERT OR IGNORE INTO seen_keys(dataset, key_value) "
                            "VALUES (?, ?)",
                            ((contract.name, value) for value in serialized),
                        )
                        key_connection.commit()
                        duplicate_count += len(chunk) - (
                            key_connection.total_changes - before
                        )

                    if (
                        contract.name == "orders"
                        and "order_purchase_timestamp" in chunk.columns
                    ):
                        timestamps = pd.to_datetime(
                            chunk["order_purchase_timestamp"], errors="coerce"
                        ).dropna()
                        if not timestamps.empty:
                            chunk_latest = timestamps.max().date().isoformat()
                            latest_order_date = max(
                                filter(None, (latest_order_date, chunk_latest))
                            )
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError):
                issues.append(f"{contract.filename}: CSV rows cannot be parsed.")
                continue

            if row_count == 0:
                issues.append(f"{contract.filename}: dataset contains no rows.")
                continue

            null_rates = {
                name: count / row_count for name, count in null_counts.items()
            }
            invalid_values = {
                name: count for name, count in invalid_counts.items() if count
            }
            invalid_ranges = {
                name: count for name, count in range_violations.items() if count
            }

            for name in contract.required_columns:
                if null_counts.get(name, 0):
                    issues.append(
                        f"{contract.filename}: {null_counts[name]} rows have "
                        f"missing required values in '{name}'."
                    )
            for name, count in invalid_values.items():
                issues.append(
                    f"{contract.filename}: {count} invalid values in '{name}'."
                )
            range_warnings = []
            for name, count in invalid_ranges.items():
                message = (
                    f"{contract.filename}: {count} values violate the configured "
                    f"range for '{name}'."
                )
                if check_primary_keys:
                    issues.append(message)
                else:
                    range_warnings.append(message)
            if check_primary_keys and duplicate_count:
                issues.append(
                    f"{contract.filename}: {duplicate_count} duplicate primary-key "
                    "rows found."
                )

            dataset_results[contract.name] = {
                "filename": contract.filename,
                "row_count": row_count,
                "column_count": len(columns),
                "duplicate_primary_key_rows": duplicate_count,
                "null_rates": null_rates,
                "latest_purchase_date": latest_order_date,
                "invalid_value_counts": invalid_values,
                "range_violation_counts": invalid_ranges,
                "warnings": range_warnings,
            }
    if issues:
        raise DatasetValidationError(issues)

    return {
        "directory": str(directory),
        "dataset_count": len(dataset_results),
        "warnings": [
            warning
            for result in dataset_results.values()
            for warning in result.get("warnings", [])
        ],
        "total_rows": sum(
            result["row_count"] for result in dataset_results.values()
        ),
        "datasets": dataset_results,
    }


def extract_null_rate_warnings(
    validation_result: dict, max_null_rate: float
) -> list[str]:
    """Return warnings for monitored fields without failing otherwise valid data."""
    warnings = []
    for dataset_name, result in validation_result["datasets"].items():
        for column_name, null_rate in result["null_rates"].items():
            if null_rate > max_null_rate:
                warnings.append(
                    f"{dataset_name}.{column_name} null rate "
                    f"{null_rate:.1%} exceeds {max_null_rate:.1%}."
                )
    return warnings
