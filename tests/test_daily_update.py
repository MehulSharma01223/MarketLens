import hashlib
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from python import daily_update, data_ingestion, etl_validation
from python.etl_validation import DatasetContract, DatasetValidationError


def _write_csv(directory, filename, records):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(directory / filename, index=False)


def _write_raw_fixtures(raw_path):
    _write_csv(
        raw_path,
        "olist_customers_dataset.csv",
        [
            {
                "customer_id": "customer-1",
                "customer_unique_id": "unique-1",
                "customer_zip_code_prefix": "01001",
                "customer_city": "city",
                "customer_state": "SP",
            }
        ],
    )
    _write_csv(
        raw_path,
        "olist_geolocation_dataset.csv",
        [
            {
                "geolocation_zip_code_prefix": "01001",
                "geolocation_lat": -23.5,
                "geolocation_lng": -46.6,
                "geolocation_city": "city",
                "geolocation_state": "SP",
            },
            {
                "geolocation_zip_code_prefix": "01001",
                "geolocation_lat": -23.6,
                "geolocation_lng": -46.7,
                "geolocation_city": "city",
                "geolocation_state": "SP",
            },
        ],
    )
    _write_csv(
        raw_path,
        "olist_order_items_dataset.csv",
        [
            {
                "order_id": "order-1",
                "order_item_id": 1,
                "product_id": "product-1",
                "seller_id": "seller-1",
                "shipping_limit_date": "2018-01-04 00:00:00",
                "price": 100.0,
                "freight_value": 1.0,
            }
        ],
    )
    _write_csv(
        raw_path,
        "olist_order_payments_dataset.csv",
        [
            {
                "order_id": "order-1",
                "payment_sequential": 1,
                "payment_type": "credit_card",
                "payment_installments": 1,
                "payment_value": 101.0,
            }
        ],
    )
    _write_csv(
        raw_path,
        "olist_order_reviews_dataset.csv",
        [
            {
                "review_id": "review-1",
                "order_id": "order-1",
                "review_score": 5,
                "review_comment_title": "Title",
                "review_comment_message": "Private review fixture",
                "review_creation_date": "2018-01-02 00:00:00",
                "review_answer_timestamp": "2018-01-03 00:00:00",
            }
        ],
    )
    _write_csv(
        raw_path,
        "olist_orders_dataset.csv",
        [
            {
                "order_id": "order-1",
                "customer_id": "customer-1",
                "order_status": "delivered",
                "order_purchase_timestamp": "2018-01-01 10:00:00",
                "order_approved_at": "2018-01-01 11:00:00",
                "order_delivered_carrier_date": "2018-01-02 00:00:00",
                "order_delivered_customer_date": "2018-01-03 00:00:00",
                "order_estimated_delivery_date": "2018-01-05 00:00:00",
            }
        ],
    )
    _write_csv(
        raw_path,
        "olist_products_dataset.csv",
        [
            {
                "product_id": "product-1",
                "product_category_name": "category",
                "product_name_lenght": 10,
                "product_description_lenght": 20,
                "product_photos_qty": 1,
                "product_weight_g": 500,
                "product_length_cm": 20,
                "product_height_cm": 10,
                "product_width_cm": 15,
            }
        ],
    )
    _write_csv(
        raw_path,
        "olist_sellers_dataset.csv",
        [
            {
                "seller_id": "seller-1",
                "seller_zip_code_prefix": "01001",
                "seller_city": "city",
                "seller_state": "SP",
            }
        ],
    )
    _write_csv(
        raw_path,
        "product_category_name_translation.csv",
        [
            {
                "product_category_name": "category",
                "product_category_name_english": "category",
            }
        ],
    )


class _FakeResult:
    def scalar_one_or_none(self):
        return date(2018, 1, 1)


class _FakeConnection:
    def __init__(self):
        self.queries = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, statement):
        query = str(statement).strip()
        self.queries.append(query)
        assert query.upper().startswith("SELECT")
        return _FakeResult()


class _FakeEngine:
    def __init__(self):
        self.connection = _FakeConnection()
        self.disposed = False

    def connect(self):
        return self.connection

    def dispose(self):
        self.disposed = True


@pytest.fixture
def raw_fixtures(tmp_path):
    raw_path = tmp_path / "raw"
    _write_raw_fixtures(raw_path)
    return raw_path


def _run_arguments(tmp_path, raw_path, **overrides):
    arguments = {
        "raw_path": raw_path,
        "processed_path": tmp_path / "processed",
        "reports_dir": tmp_path / "reports",
        "model_dir": tmp_path / "models",
        "now": datetime(2018, 1, 3, tzinfo=timezone.utc),
        "max_data_age_days": 14,
    }
    arguments.update(overrides)
    return arguments


def test_raw_and_processed_contracts_match_existing_cleaner_and_sql_schema():
    cleaner_source = (PROJECT_ROOT / "python" / "data_cleaning.py").read_text(
        encoding="utf-8"
    )
    for contract in etl_validation.RAW_DATASETS:
        assert f'"{contract.filename}"' in cleaner_source

    schema_sql = (PROJECT_ROOT / "sql" / "schema.sql").read_text(
        encoding="utf-8"
    )
    for contract in etl_validation.PROCESSED_DATASETS:
        match = re.search(
            rf"CREATE TABLE IF NOT EXISTS\s+{re.escape(contract.name)}\s*"
            r"\((.*?)\n\);",
            schema_sql,
            flags=re.IGNORECASE | re.DOTALL,
        )
        assert match is not None, contract.name
        schema_columns = set()
        for line in match.group(1).splitlines():
            definition = line.strip().rstrip(",")
            if not definition or definition.startswith("--"):
                continue
            column_name = definition.split()[0]
            if column_name.upper() not in {
                "PRIMARY",
                "FOREIGN",
                "UNIQUE",
                "CHECK",
                "CONSTRAINT",
            }:
                schema_columns.add(column_name)
        assert set(contract.columns) == schema_columns

    assert len(etl_validation.RAW_DATASETS) == 9
    assert len(etl_validation.PROCESSED_DATASETS) == 9
    assert [
        (contract.name, contract.filename)
        for contract in etl_validation.PROCESSED_DATASETS
    ] == [
        (step["table"], step["file"])
        for step in data_ingestion.INGESTION_PIPELINE
    ]


def test_validation_accepts_reordered_columns_and_reports_empty_or_bad_schema(
    tmp_path,
):
    contract = DatasetContract(
        "sample",
        "sample.csv",
        ("id", "amount"),
        primary_key=("id",),
        numeric_columns=("amount",),
        required_columns=("id",),
    )
    _write_csv(tmp_path, "sample.csv", [{"amount": 2.5, "id": "one"}])

    result = etl_validation.validate_dataset_directory(
        tmp_path, (contract,), check_primary_keys=True
    )
    assert result["datasets"]["sample"]["row_count"] == 1

    (tmp_path / "sample.csv").write_text("id,amount,extra\none,2.5,x\n")
    with pytest.raises(DatasetValidationError, match="unexpected"):
        etl_validation.validate_dataset_directory(
            tmp_path, (contract,), check_primary_keys=True
        )

    (tmp_path / "sample.csv").write_text("id,amount\n")
    with pytest.raises(DatasetValidationError, match="no rows"):
        etl_validation.validate_dataset_directory(
            tmp_path, (contract,), check_primary_keys=True
        )

    (tmp_path / "sample.csv").write_text("")
    with pytest.raises(DatasetValidationError, match="file is empty"):
        etl_validation.validate_dataset_directory(
            tmp_path, (contract,), check_primary_keys=True
        )


def test_validation_rejects_missing_columns_duplicate_keys_nulls_and_bad_types(
    tmp_path,
):
    contract = DatasetContract(
        "sample",
        "sample.csv",
        ("id", "amount"),
        primary_key=("id",),
        numeric_columns=("amount",),
        required_columns=("id", "amount"),
    )
    _write_csv(
        tmp_path,
        "sample.csv",
        [
            {"id": "one", "amount": "bad"},
            {"id": "one", "amount": None},
        ],
    )

    with pytest.raises(DatasetValidationError) as error:
        etl_validation.validate_dataset_directory(
            tmp_path, (contract,), check_primary_keys=True, chunk_size=1
        )
    message = str(error.value)
    assert "duplicate primary-key rows" in message
    assert "invalid values in 'amount'" in message
    assert "missing required values in 'amount'" in message

    _write_csv(tmp_path, "sample.csv", [{"id": "one"}])
    with pytest.raises(DatasetValidationError, match="missing=\\['amount'\\]"):
        etl_validation.validate_dataset_directory(
            tmp_path, (contract,), check_primary_keys=True
        )


def test_range_rules_keep_valid_review_scores_and_zero_freight(tmp_path):
    review_contract = DatasetContract(
        "reviews",
        "reviews.csv",
        ("score",),
        numeric_columns=("score",),
        required_columns=("score",),
        range_rules={"score": (1.0, 5.0)},
    )
    _write_csv(
        tmp_path,
        "reviews.csv",
        [{"score": 1}, {"score": 3}, {"score": 5}],
    )
    result = etl_validation.validate_dataset_directory(
        tmp_path, (review_contract,), check_primary_keys=False
    )
    assert result["total_rows"] == 3

    _write_csv(tmp_path, "reviews.csv", [{"score": 0}])
    with pytest.raises(DatasetValidationError, match="range"):
        etl_validation.validate_dataset_directory(
            tmp_path, (review_contract,), check_primary_keys=True
        )

    items_contract = DatasetContract(
        "items",
        "items.csv",
        ("price", "freight_value"),
        numeric_columns=("price", "freight_value"),
        required_columns=("price", "freight_value"),
        range_rules={"price": (0.0, None), "freight_value": (0.0, None)},
        exclusive_min_columns=("price",),
    )
    _write_csv(
        tmp_path,
        "items.csv",
        [{"price": 1.0, "freight_value": 0.0}],
    )
    etl_validation.validate_dataset_directory(
        tmp_path, (items_contract,), check_primary_keys=True
    )
    _write_csv(
        tmp_path,
        "items.csv",
        [{"price": 0.0, "freight_value": 0.0}],
    )
    with pytest.raises(DatasetValidationError, match="range"):
        etl_validation.validate_dataset_directory(
            tmp_path, (items_contract,), check_primary_keys=True
        )

    review_spec = next(
        contract
        for contract in etl_validation.PROCESSED_DATASETS
        if contract.name == "order_reviews"
    )
    payment_spec = next(
        contract
        for contract in etl_validation.PROCESSED_DATASETS
        if contract.name == "order_items"
    )
    assert "review_score" not in review_spec.exclusive_min_columns
    assert "price" in payment_spec.exclusive_min_columns
    assert "freight_value" not in payment_spec.exclusive_min_columns


def test_freshness_and_anomaly_thresholds_report_warnings():
    current = {
        "datasets": {
            "orders": {"row_count": 160},
            "customers": {"row_count": 100},
        }
    }
    previous = {
        "dataset_validation": {
            "datasets": {
                "orders": {"row_count": 100},
                "customers": {"row_count": 100},
            }
        }
    }
    warnings = daily_update._row_count_warnings(current, previous, 0.5)
    assert len(warnings) == 1
    assert "orders row count changed by 60.0%" in warnings[0]

    freshness = daily_update._source_freshness(
        "2018-01-01", datetime(2018, 1, 20, tzinfo=timezone.utc), 14
    )
    assert freshness["age_days"] == 19
    assert freshness["warnings"]


def test_raw_payment_quality_rule_is_reported_for_existing_cleaner_to_filter(
    tmp_path,
):
    contract = next(
        item
        for item in etl_validation.RAW_DATASETS
        if item.name == "order_payments"
    )
    _write_csv(
        tmp_path,
        contract.filename,
        [
            {
                "order_id": "order",
                "payment_sequential": 1,
                "payment_type": "credit_card",
                "payment_installments": 1,
                "payment_value": 0,
            }
        ],
    )

    result = etl_validation.validate_dataset_directory(
        tmp_path, (contract,), check_primary_keys=False
    )

    assert result["datasets"]["order_payments"]["row_count"] == 1
    assert result["warnings"]
    assert "payment_value" in result["warnings"][0]


def test_latest_successful_run_ignores_failed_run(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "etl_run_old.json").write_text(
        json.dumps({"status": "success", "started_at": "2026-01-01"}),
        encoding="utf-8",
    )
    (reports / "etl_run_new.json").write_text(
        json.dumps({"status": "failed", "started_at": "2026-01-02"}),
        encoding="utf-8",
    )

    latest = daily_update._latest_successful_report(reports)

    assert latest["started_at"] == "2026-01-01"


def test_dry_run_validates_and_cleans_without_database_or_publication(
    tmp_path, raw_fixtures
):
    processed_path = tmp_path / "processed"
    processed_path.mkdir()
    sentinel = processed_path / "preserve.txt"
    sentinel.write_text("unchanged", encoding="utf-8")

    summary = daily_update.run_pipeline(
        **_run_arguments(
            tmp_path,
            raw_fixtures,
            dry_run=True,
            ingestion_function=Mock(
                side_effect=AssertionError("Dry run must not ingest.")
            ),
            engine_factory=Mock(
                side_effect=AssertionError(
                    "Dry run must not connect to the database."
                )
            ),
        )
    )

    assert summary["status"] == "dry_run_passed"
    assert summary["exit_code"] == 0
    assert [step["step_name"] for step in summary["steps"]] == [
        "production_model_snapshot",
        "raw_validation",
        "cleaning",
        "processed_validation",
        "source_freshness",
        "ingestion",
        "database_freshness",
        "publish_processed_datasets",
        "report",
    ]
    assert summary["dataset_validation"]["total_rows"] == 9
    assert not summary["database_committed"]
    assert sentinel.read_text(encoding="utf-8") == "unchanged"
    assert not (processed_path / "orders_cleaned.csv").exists()
    report = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8"))
    assert report["run_id"] == summary["run_id"]
    assert "Private review fixture" not in json.dumps(report)
    assert report["steps"][-1]["step_name"] == "report"
    log_text = (tmp_path / "reports" / "daily_update.jsonl").read_text(
        encoding="utf-8"
    )
    assert summary["run_id"] in log_text
    assert "Private review fixture" not in log_text


def test_successful_run_ingests_then_publishes_and_records_safe_metrics(
    tmp_path, raw_fixtures
):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    initial_hashes = {}
    for filename in daily_update.MODEL_ARTIFACT_FILENAMES:
        artifact = model_dir / filename
        artifact.write_bytes(("protected:" + filename).encode("utf-8"))
        initial_hashes[filename] = hashlib.sha256(artifact.read_bytes()).hexdigest()

    processed_path = tmp_path / "processed"
    processed_path.mkdir()
    (processed_path / "keep.txt").write_text("preserved", encoding="utf-8")
    ingestion_paths = []

    def fake_ingestion(staging_path):
        ingestion_paths.append(Path(staging_path))
        assert all(
            (Path(staging_path) / contract.filename).is_file()
            for contract in etl_validation.PROCESSED_DATASETS
        )
        return {
            "inserted": 9,
            "updated": 0,
            "unchanged": 0,
            "total_attempted": 9,
            "tables": [],
        }

    engine = _FakeEngine()
    summary = daily_update.run_pipeline(
        **_run_arguments(
            tmp_path,
            raw_fixtures,
            processed_path=processed_path,
            model_dir=model_dir,
            ingestion_function=fake_ingestion,
            engine_factory=lambda: engine,
        )
    )

    assert summary["status"] == "success"
    assert summary["exit_code"] == 0
    assert summary["database_committed"]
    assert summary["ingestion_counts"]["inserted"] == 9
    assert len(ingestion_paths) == 1
    step_results = {
        step["step_name"]: step for step in summary["steps"]
    }
    assert step_results["cleaning"]["result"] == {
        "input_rows": 10,
        "output_rows": 9,
    }
    assert step_results["raw_validation"]["result"]["total_rows"] == 10
    assert step_results["processed_validation"]["result"]["total_rows"] == 9
    assert engine.connection.queries
    assert engine.disposed
    assert (processed_path / "keep.txt").read_text(encoding="utf-8") == "preserved"
    assert all(
        (processed_path / contract.filename).is_file()
        for contract in etl_validation.PROCESSED_DATASETS
    )
    for filename, initial_hash in initial_hashes.items():
        final_hash = hashlib.sha256(
            (model_dir / filename).read_bytes()
        ).hexdigest()
        assert final_hash == initial_hash


def test_repeated_orchestration_delegates_rerun_to_idempotent_upsert(
    tmp_path, raw_fixtures
):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for filename in daily_update.MODEL_ARTIFACT_FILENAMES:
        (model_dir / filename).write_bytes(b"test artifact")

    database_rows = set()
    ingestion_counts = []

    def fake_ingestion(staging_path):
        assert (Path(staging_path) / "orders_cleaned.csv").is_file()
        if "order-1" in database_rows:
            counts = {
                "inserted": 0,
                "updated": 0,
                "unchanged": 1,
                "total_attempted": 1,
                "tables": [],
            }
        else:
            database_rows.add("order-1")
            counts = {
                "inserted": 1,
                "updated": 0,
                "unchanged": 0,
                "total_attempted": 1,
                "tables": [],
            }
        ingestion_counts.append(counts)
        return counts

    def fake_engine_factory():
        return _FakeEngine()

    arguments = _run_arguments(
        tmp_path,
        raw_fixtures,
        model_dir=model_dir,
        ingestion_function=fake_ingestion,
        engine_factory=fake_engine_factory,
    )
    first = daily_update.run_pipeline(**arguments)
    second = daily_update.run_pipeline(**arguments)

    assert first["status"] == second["status"] == "success"
    assert ingestion_counts[0]["inserted"] == 1
    assert ingestion_counts[1]["unchanged"] == 1
    assert len(database_rows) == 1
    assert second["previous_successful_run"] == first["started_at"]


def test_missing_raw_file_stops_before_cleaning_or_database(
    tmp_path, raw_fixtures
):
    (raw_fixtures / "olist_orders_dataset.csv").unlink()
    summary = daily_update.run_pipeline(
        **_run_arguments(
            tmp_path,
            raw_fixtures,
            cleaning_function=Mock(
                side_effect=AssertionError(
                    "Cleaning must not start with missing source files."
                )
            ),
            ingestion_function=Mock(
                side_effect=AssertionError(
                    "Ingestion must not start with missing source files."
                )
            ),
            engine_factory=Mock(
                side_effect=AssertionError("No database connection expected.")
            ),
        )
    )

    assert summary["status"] == "failed"
    assert summary["exit_code"] == 1
    assert summary["steps"][1]["step_name"] == "raw_validation"
    assert summary["steps"][1]["status"] == "failed"
    skipped_steps = {
        "cleaning",
        "processed_validation",
        "source_freshness",
        "ingestion",
        "database_freshness",
        "publish_processed_datasets",
    }
    steps = {step["step_name"]: step for step in summary["steps"]}
    assert all(steps[name]["status"] == "skipped" for name in skipped_steps)
    assert steps["report"]["status"] == "success"


def test_ingestion_failure_stops_publish_and_database_freshness(
    tmp_path, raw_fixtures
):
    processed_path = tmp_path / "processed"
    processed_path.mkdir()
    old_output = processed_path / "orders_cleaned.csv"
    old_output.write_text("old,output\n", encoding="utf-8")
    calls = []

    def failing_ingestion(_staging_path):
        calls.append("ingestion")
        assert _staging_path.is_dir()
        raise RuntimeError("Injected unit-test ingestion failure")

    summary = daily_update.run_pipeline(
        **_run_arguments(
            tmp_path,
            raw_fixtures,
            processed_path=processed_path,
            ingestion_function=failing_ingestion,
            engine_factory=Mock(
                side_effect=AssertionError(
                    "Database freshness must not follow failed ingestion."
                )
            ),
        )
    )

    assert summary["status"] == "failed"
    assert summary["exit_code"] == 1
    assert not summary["database_committed"]
    assert calls == ["ingestion"]
    assert old_output.read_text(encoding="utf-8") == "old,output\n"
    steps = {step["step_name"]: step for step in summary["steps"]}
    assert steps["ingestion"]["status"] == "failed"
    assert steps["database_freshness"]["status"] == "skipped"
    assert steps["publish_processed_datasets"]["status"] == "skipped"


def test_failed_cleaning_skips_all_dependent_steps(tmp_path, raw_fixtures):
    def failing_cleaning(**kwargs):
        assert "raw_path" in kwargs
        raise RuntimeError("cleaning fixture failure")

    summary = daily_update.run_pipeline(
        **_run_arguments(
            tmp_path,
            raw_fixtures,
            cleaning_function=failing_cleaning,
            ingestion_function=Mock(
                side_effect=AssertionError(
                    "Ingestion must not follow failed cleaning."
                )
            ),
            engine_factory=Mock(
                side_effect=AssertionError(
                    "No database connection expected."
                )
            ),
        )
    )
    steps = {step["step_name"]: step for step in summary["steps"]}

    assert summary["status"] == "failed"
    assert steps["cleaning"]["status"] == "failed"
    assert steps["processed_validation"]["status"] == "skipped"
    assert steps["ingestion"]["status"] == "skipped"


def test_processed_publication_rolls_back_files_on_copy_error(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    target = tmp_path / "processed"
    staging.mkdir()
    target.mkdir()
    for contract in etl_validation.PROCESSED_DATASETS:
        (staging / contract.filename).write_text(
            "new-content", encoding="utf-8"
        )
        (target / contract.filename).write_text(
            "old-content", encoding="utf-8"
        )

    original_copy = daily_update.shutil.copyfile
    calls = 0

    def fail_second_copy(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected copy error")
        return original_copy(source, destination)

    monkeypatch.setattr(daily_update.shutil, "copyfile", fail_second_copy)
    with pytest.raises(OSError, match="injected copy error"):
        daily_update.publish_processed_datasets(staging, target)

    assert all(
        (target / contract.filename).read_text(encoding="utf-8")
        == "old-content"
        for contract in etl_validation.PROCESSED_DATASETS
    )


def test_pipeline_has_no_model_training_or_candidate_promotion_path():
    source = (PROJECT_ROOT / "python" / "daily_update.py").read_text(
        encoding="utf-8"
    )
    assert "train_delay_model" not in source
    assert "train_sentiment" not in source
    assert "joblib.dump" not in source
    assert "models/candidates" not in source
    assert "feature_engineering" not in source
