import sys
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import Column, Integer, MetaData, String, Table
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql.dml import Insert as PostgreSQLInsert
from sqlalchemy.sql.elements import TextClause

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python"))

from python import data_ingestion


def _make_tables():
    metadata = MetaData()
    return {
        "orders": Table(
            "orders",
            metadata,
            Column("order_id", String, primary_key=True),
            Column("status", String),
        ),
        "order_items": Table(
            "order_items",
            metadata,
            Column("order_id", String, primary_key=True),
            Column("order_item_id", Integer, primary_key=True),
            Column("price", Integer),
        ),
    }


class _FakeConnection:
    def __init__(self, pending_state, engine):
        self.pending_state = pending_state
        self.engine = engine

    def execute(self, statement, parameters=None):
        if isinstance(statement, TextClause):
            return None

        assert isinstance(statement, PostgreSQLInsert)
        table = statement.table
        self.engine.insert_attempts += 1
        if self.engine.fail_on_batch == self.engine.insert_attempts:
            raise RuntimeError("Injected batch failure")

        records = parameters if isinstance(parameters, list) else [parameters]
        rows = self.pending_state.setdefault(table.name, {})
        primary_key_columns = [column.name for column in table.primary_key.columns]
        update_columns = [
            column.name for column in table.columns
            if column.name not in primary_key_columns
        ]
        self.engine.successful_batches += 1

        for record in records:
            key = tuple(record[name] for name in primary_key_columns)
            existing = rows.get(key)
            if existing is None:
                rows[key] = dict(record)
                self.engine.applied_inserts += 1
            elif any(existing[name] != record[name] for name in update_columns):
                rows[key] = dict(record)
                self.engine.applied_updates += 1
            else:
                self.engine.applied_unchanged += 1
        return None


class _FakeEngine:
    def __init__(self, initial_state=None, fail_on_batch=None):
        self.state = deepcopy(initial_state or {})
        self.fail_on_batch = fail_on_batch
        self.insert_attempts = 0
        self.successful_batches = 0
        self.applied_inserts = 0
        self.applied_updates = 0
        self.applied_unchanged = 0
        self.commits = 0
        self.rollbacks = 0

    @contextmanager
    def begin(self):
        pending_state = deepcopy(self.state)
        connection = _FakeConnection(pending_state, self)
        try:
            yield connection
        except BaseException:
            self.rollbacks += 1
            raise
        else:
            self.state = pending_state
            self.commits += 1


def _fake_classify_batch(connection, table, records):
    rows = connection.pending_state.setdefault(table.name, {})
    primary_key_columns = [column.name for column in table.primary_key.columns]
    update_columns = [
        column.name for column in table.columns
        if column.name not in primary_key_columns
    ]
    inserted = updated = unchanged = 0

    for record in records:
        key = tuple(record[name] for name in primary_key_columns)
        existing = rows.get(key)
        if existing is None:
            inserted += 1
        elif any(existing[name] != record[name] for name in update_columns):
            updated += 1
        else:
            unchanged += 1
    return inserted, updated, unchanged


def _configure_fake_ingestion(
    monkeypatch, datasets, tables, initial_state=None, fail_on_batch=None
):
    engine = _FakeEngine(initial_state, fail_on_batch)

    def fake_table(table_name, *args, **kwargs):
        assert len(args) == 1
        assert "autoload_with" in kwargs
        return tables[table_name]

    monkeypatch.setattr(data_ingestion, "_read_required_datasets", lambda: datasets)
    monkeypatch.setattr(data_ingestion, "get_db_engine", lambda: engine)
    monkeypatch.setattr(data_ingestion, "Table", fake_table)
    monkeypatch.setattr(data_ingestion, "classify_batch", _fake_classify_batch)
    return engine


def test_schema_bootstrap_is_non_destructive_and_idempotent():
    schema_path = PROJECT_ROOT / "sql" / "schema.sql"
    schema_sql = schema_path.read_text(encoding="utf-8").upper()

    assert "DROP" not in schema_sql
    assert "TRUNCATE" not in schema_sql
    assert "DELETE FROM" not in schema_sql
    assert schema_sql.count("CREATE TABLE IF NOT EXISTS") == 9
    assert schema_sql.count("CREATE INDEX IF NOT EXISTS") == 6


def test_single_column_primary_key_upsert_compiles():
    table = _make_tables()["orders"]
    statement = data_ingestion.build_upsert_statement(table)
    compiled = str(statement.compile(dialect=postgresql.dialect()))

    assert "ON CONFLICT (order_id) DO UPDATE SET status = excluded.status" in compiled
    assert "IS DISTINCT FROM excluded.status" in compiled


def test_composite_primary_key_upsert_compiles():
    table = _make_tables()["order_items"]
    statement = data_ingestion.build_upsert_statement(table)
    compiled = str(statement.compile(dialect=postgresql.dialect()))

    assert (
        "ON CONFLICT (order_id, order_item_id) "
        "DO UPDATE SET price = excluded.price"
    ) in compiled
    assert "IS DISTINCT FROM excluded.price" in compiled


def test_batch_classification_query_compiles_for_changed_conflicts():
    table = _make_tables()["order_items"]
    records = [{"order_id": "o1", "order_item_id": 1, "price": 25}]

    statement = data_ingestion.build_batch_classification_statement(table, records)
    compiled = str(statement.compile(dialect=postgresql.dialect()))

    assert "LEFT OUTER JOIN order_items" in compiled
    assert "IS DISTINCT FROM incoming.price" in compiled
    assert "FILTER (WHERE" in compiled


def test_manifest_orders_all_foreign_key_parents_before_dependents():
    positions = {
        step["table"]: index
        for index, step in enumerate(data_ingestion.INGESTION_PIPELINE)
    }
    dependencies = [
        ("customers", "orders"),
        ("orders", "order_items"),
        ("products", "order_items"),
        ("sellers", "order_items"),
        ("orders", "order_payments"),
        ("orders", "order_reviews"),
    ]

    for parent, child in dependencies:
        assert positions[parent] < positions[child]


def test_missing_required_csv_stops_before_database_access(monkeypatch, tmp_path):
    monkeypatch.setattr(data_ingestion, "PROCESSED_PATH", tmp_path)
    monkeypatch.setattr(
        data_ingestion,
        "get_db_engine",
        lambda: pytest.fail("Database engine must not be requested for missing CSVs."),
    )

    with pytest.raises(FileNotFoundError, match="Required processed CSV"):
        data_ingestion.ingest_data()


def test_repeated_ingestion_turns_insert_into_unchanged(monkeypatch, capsys):
    tables = _make_tables()
    datasets = [
        (
            {"table": "orders", "file": "orders.csv"},
            pd.DataFrame([{"order_id": "o1", "status": "delivered"}]),
        )
    ]
    engine = _configure_fake_ingestion(monkeypatch, datasets, tables)

    data_ingestion.ingest_data()
    first_output = capsys.readouterr().out
    data_ingestion.ingest_data()
    second_output = capsys.readouterr().out

    assert "inserted=1, updated=0, unchanged=0, total_attempted=1" in first_output
    assert "inserted=0, updated=0, unchanged=1, total_attempted=1" in second_output
    assert engine.applied_inserts == 1
    assert engine.applied_updates == 0
    assert engine.applied_unchanged == 1
    assert len(engine.state["orders"]) == 1


def test_success_report_has_exact_insert_update_unchanged_counts(monkeypatch, capsys):
    tables = _make_tables()
    initial_state = {
        "orders": {
            ("change",): {"order_id": "change", "status": "old"},
            ("same",): {"order_id": "same", "status": "stable"},
            ("preserve",): {"order_id": "preserve", "status": "untouched"},
        }
    }
    datasets = [
        (
            {"table": "orders", "file": "orders.csv"},
            pd.DataFrame(
                [
                    {"order_id": "new", "status": "created"},
                    {"order_id": "change", "status": "new"},
                    {"order_id": "same", "status": "stable"},
                ]
            ),
        )
    ]
    engine = _configure_fake_ingestion(
        monkeypatch, datasets, tables, initial_state=initial_state
    )

    data_ingestion.ingest_data()
    output = capsys.readouterr().out

    assert engine.commits == 1
    assert "inserted=1, updated=1, unchanged=1, total_attempted=3" in output
    assert "inserted=1, updated=1, unchanged=1, total_attempted=3" in output.split(
        "[COMPLETE] "
    )[-1]
    assert engine.applied_inserts == 1
    assert engine.applied_updates == 1
    assert engine.applied_unchanged == 1
    assert engine.state["orders"][("preserve",)]["status"] == "untouched"


def test_unchanged_conflict_does_not_apply_an_update(monkeypatch, capsys):
    tables = _make_tables()
    initial_state = {
        "orders": {("same",): {"order_id": "same", "status": "stable"}}
    }
    datasets = [
        (
            {"table": "orders", "file": "orders.csv"},
            pd.DataFrame([{"order_id": "same", "status": "stable"}]),
        )
    ]
    engine = _configure_fake_ingestion(
        monkeypatch, datasets, tables, initial_state=initial_state
    )

    data_ingestion.ingest_data()
    output = capsys.readouterr().out

    assert "inserted=0, updated=0, unchanged=1, total_attempted=1" in output
    assert engine.applied_updates == 0
    assert engine.applied_unchanged == 1


def test_later_batch_failure_rolls_back_and_emits_no_success_report(
    monkeypatch, capsys
):
    tables = _make_tables()
    datasets = [
        (
            {"table": "orders", "file": "orders.csv"},
            pd.DataFrame(
                [
                    {"order_id": "o1", "status": "new"},
                    {"order_id": "o2", "status": "new"},
                ]
            ),
        )
    ]
    engine = _configure_fake_ingestion(
        monkeypatch, datasets, tables, fail_on_batch=2
    )
    monkeypatch.setattr(data_ingestion, "BATCH_SIZE", 1)

    with pytest.raises(RuntimeError, match="Injected batch failure"):
        data_ingestion.ingest_data()
    output = capsys.readouterr().out

    assert engine.successful_batches == 1
    assert engine.commits == 0
    assert engine.rollbacks == 1
    assert engine.state == {}
    assert "[COMMITTED]" not in output
    assert "[COMPLETE]" not in output
    assert "inserted=" not in output
