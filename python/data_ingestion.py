"""
MarketLens: Data Ingestion Pipeline
Upserts processed CSV datasets into PostgreSQL in foreign-key order.
"""

from pathlib import Path

import pandas as pd
from sqlalchemy import (
    MetaData,
    Table,
    and_,
    column,
    false,
    func,
    not_,
    or_,
    select,
    text,
    values,
)
from sqlalchemy.dialects.postgresql import insert as postgresql_insert

from db_connection import get_db_engine

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_PATH = BASE_DIR / "data" / "processed"
BATCH_SIZE = 5000

# No datasets are optional. Add a filename here only if its absence is valid.
OPTIONAL_FILES = frozenset()

# Keep this order aligned with the foreign-key dependencies in schema.sql.
INGESTION_PIPELINE = [
    {"table": "geolocation", "file": "geolocation_cleaned.csv"},
    {"table": "customers", "file": "customers_cleaned.csv"},
    {"table": "sellers", "file": "sellers_cleaned.csv"},
    {"table": "product_category_translation", "file": "category_translation_cleaned.csv"},
    {"table": "products", "file": "products_cleaned.csv"},
    {"table": "orders", "file": "orders_cleaned.csv"},
    {"table": "order_items", "file": "order_items_cleaned.csv"},
    {"table": "order_payments", "file": "payments_cleaned.csv"},
    {"table": "order_reviews", "file": "reviews_cleaned.csv"},
]


def build_upsert_statement(table: Table):
    """Create an insert that updates changed rows using the table's primary key."""
    primary_key_columns = [column.name for column in table.primary_key.columns]
    if not primary_key_columns:
        raise ValueError(f"Table '{table.name}' has no primary key for conflict handling.")

    insert_statement = postgresql_insert(table)
    update_columns = [
        column.name for column in table.columns
        if column.name not in primary_key_columns
    ]

    if not update_columns:
        return insert_statement.on_conflict_do_nothing(
            index_elements=[table.c[name] for name in primary_key_columns]
        )

    changed_value = or_(
        *(
            table.c[name].is_distinct_from(insert_statement.excluded[name])
            for name in update_columns
        )
    )
    return insert_statement.on_conflict_do_update(
        index_elements=[table.c[name] for name in primary_key_columns],
        set_={name: insert_statement.excluded[name] for name in update_columns},
        where=changed_value,
    )


def build_batch_classification_statement(table: Table, records):
    """Count inserts, changed conflicts, and unchanged conflicts for one batch."""
    primary_key_columns = [column.name for column in table.primary_key.columns]
    if not primary_key_columns:
        raise ValueError(f"Table '{table.name}' has no primary key for conflict handling.")
    if not records:
        raise ValueError("Cannot classify an empty ingestion batch.")

    column_names = list(table.columns.keys())
    incoming = values(
        *(column(name, table.c[name].type) for name in column_names),
        name="incoming",
    ).data([tuple(record[name] for name in column_names) for record in records]).alias("incoming")

    matches_primary_key = and_(
        *(table.c[name] == incoming.c[name] for name in primary_key_columns)
    )
    existing_row = table.c[primary_key_columns[0]].is_not(None)
    missing_row = table.c[primary_key_columns[0]].is_(None)
    update_columns = [
        name for name in column_names if name not in primary_key_columns
    ]

    inserted_count = func.count().filter(missing_row).label("inserted")
    if update_columns:
        changed_value = or_(
            *(table.c[name].is_distinct_from(incoming.c[name]) for name in update_columns)
        )
        updated_count = func.count().filter(and_(existing_row, changed_value)).label("updated")
        unchanged_count = func.count().filter(
            and_(existing_row, not_(changed_value))
        ).label("unchanged")
    else:
        updated_count = func.count().filter(false()).label("updated")
        unchanged_count = func.count().filter(existing_row).label("unchanged")

    return (
        select(inserted_count, updated_count, unchanged_count)
        .select_from(incoming.outerjoin(table, matches_primary_key))
    )


def classify_batch(conn, table: Table, records):
    result = conn.execute(build_batch_classification_statement(table, records)).one()
    counts = tuple(int(value) for value in result)
    if sum(counts) != len(records):
        raise RuntimeError(
            f"Could not classify every incoming row for table '{table.name}'."
        )
    return counts


def _read_required_datasets(processed_path=None):
    source_path = Path(processed_path) if processed_path is not None else PROCESSED_PATH
    missing_required = [
        step["file"]
        for step in INGESTION_PIPELINE
        if step["file"] not in OPTIONAL_FILES
        and not (source_path / step["file"]).is_file()
    ]
    if missing_required:
        missing_list = ", ".join(missing_required)
        raise FileNotFoundError(
            f"Required processed CSV file(s) are missing from {source_path}: "
            f"{missing_list}"
        )

    datasets = []
    for step in INGESTION_PIPELINE:
        file_path = source_path / step["file"]
        if not file_path.is_file():
            print(f"[SKIP] Optional dataset is not present: {file_path}")
            continue

        df = pd.read_csv(file_path)
        for column in (
            "customer_zip_code_prefix",
            "seller_zip_code_prefix",
            "geolocation_zip_code_prefix",
        ):
            if column in df.columns:
                df[column] = df[column].astype(str).str.zfill(5)
        datasets.append((step, df))

    return datasets


def ingest_data(processed_path=None):
    datasets = (
        _read_required_datasets()
        if processed_path is None
        else _read_required_datasets(processed_path)
    )
    engine = get_db_engine()
    metadata = MetaData()
    committed_counts = []

    print("[INGESTION] Starting transactional PostgreSQL upsert...\n")

    # The table lock keeps the classification snapshot stable until the
    # matching upserts complete. The transaction covers every table and batch.
    with engine.begin() as conn:
        for step, df in datasets:
            table_name = step["table"]
            table = Table(table_name, metadata, autoload_with=conn)
            expected_columns = set(table.columns.keys())
            actual_columns = set(df.columns)
            if actual_columns != expected_columns:
                missing_columns = sorted(expected_columns - actual_columns)
                unexpected_columns = sorted(actual_columns - expected_columns)
                raise ValueError(
                    f"Column mismatch for '{step['file']}' and table '{table_name}'. "
                    f"Missing: {missing_columns}; unexpected: {unexpected_columns}."
                )

            primary_key_columns = [
                column.name for column in table.primary_key.columns
            ]
            if not primary_key_columns:
                raise ValueError(
                    f"Table '{table_name}' has no primary key for conflict handling."
                )
            if df.duplicated(subset=primary_key_columns).any():
                raise ValueError(
                    f"Input file '{step['file']}' contains duplicate primary keys."
                )

            print(f"--> Processing {step['file']} for '{table_name}'...")
            nullable_df = df.astype(object).where(pd.notna(df), None)
            records = nullable_df.to_dict(orient="records")
            statement = build_upsert_statement(table)
            table_counts = {
                "inserted": 0,
                "updated": 0,
                "unchanged": 0,
            }

            if records:
                conn.execute(
                    text(f'LOCK TABLE "{table_name}" IN SHARE ROW EXCLUSIVE MODE')
                )
                batch_size = min(BATCH_SIZE, max(1, 60000 // len(table.columns)))
                for offset in range(0, len(records), batch_size):
                    batch = records[offset : offset + batch_size]
                    batch_counts = classify_batch(conn, table, batch)
                    conn.execute(statement, batch)
                    for key, value in zip(table_counts, batch_counts):
                        table_counts[key] += value

            if sum(table_counts.values()) != len(records):
                raise RuntimeError(
                    f"Ingestion counts do not match attempted rows for '{table_name}'."
                )
            committed_counts.append(
                {
                    "table": table_name,
                    **table_counts,
                    "total_attempted": len(records),
                }
            )

    totals = {
        key: sum(table_counts[key] for table_counts in committed_counts)
        for key in ("inserted", "updated", "unchanged", "total_attempted")
    }
    print("\n[COMMITTED] Ingestion results:")
    for table_counts in committed_counts:
        print(
            f"  {table_counts['table']}: "
            f"inserted={table_counts['inserted']}, "
            f"updated={table_counts['updated']}, "
            f"unchanged={table_counts['unchanged']}, "
            f"total_attempted={table_counts['total_attempted']}"
        )

    print(
        "[COMPLETE] "
        f"inserted={totals['inserted']}, updated={totals['updated']}, "
        f"unchanged={totals['unchanged']}, "
        f"total_attempted={totals['total_attempted']}"
    )
    return {
        "tables": committed_counts,
        **totals,
    }


if __name__ == "__main__":
    ingest_data()
