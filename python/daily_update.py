"""Validated, idempotent daily ETL orchestration for MarketLens."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

if __package__:
    from . import data_cleaning, data_ingestion
    from .etl_validation import (
        PROCESSED_DATASETS,
        RAW_DATASETS,
        DatasetValidationError,
        extract_null_rate_warnings,
        validate_dataset_directory,
    )
else:
    import data_cleaning
    import data_ingestion
    from etl_validation import (
        PROCESSED_DATASETS,
        RAW_DATASETS,
        DatasetValidationError,
        extract_null_rate_warnings,
        validate_dataset_directory,
    )

DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "etl"
MODEL_ARTIFACT_FILENAMES = (
    "delivery_delay_model.pkl",
    "le_customer_state.pkl",
    "le_seller_state.pkl",
    "sentiment_model.pkl",
    "tfidf_vectorizer.pkl",
)
MAX_REPORT_HISTORY = 30
LOG_MAX_BYTES = 2_000_000
LOG_BACKUP_COUNT = 5
DEFAULT_MAX_ROW_CHANGE_RATIO = 0.50
DEFAULT_MAX_NULL_RATE = 0.25
DEFAULT_MAX_DATA_AGE_DAYS = 14


class ProcessedPublicationError(RuntimeError):
    """Raised when a failed CSV publish cannot restore all prior files."""


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "etl_event", {})
        event.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        event.setdefault("level", record.levelname)
        event.setdefault("message", record.getMessage())
        return json.dumps(event, sort_keys=True, ensure_ascii=True)


class _ConsoleLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "etl_event", {})
        run_id = event.get("run_id", "-")
        step = event.get("step_name", "pipeline")
        status = event.get("status", record.levelname.lower())
        duration = event.get("duration_seconds")
        duration_text = f" ({duration:.2f}s)" if duration is not None else ""
        detail = event.get("error_summary") or event.get("message", "")
        return f"[{run_id}] {step}: {status}{duration_text} {detail}".rstrip()


def configure_logging(reports_dir: Path) -> logging.Logger:
    reports_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("marketlens.etl")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    file_handler = RotatingFileHandler(
        reports_dir / "daily_update.jsonl",
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(_JsonLogFormatter())
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(_ConsoleLogFormatter())
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def _safe_error_summary(error: Exception) -> tuple[str, str]:
    category = type(error).__name__
    if isinstance(error, SQLAlchemyError):
        return category, "Database operation failed; details were withheld from logs."
    if isinstance(error, DatasetValidationError):
        message = "; ".join(error.issues)
        message = re.sub(
            r"(?i)(password|passwd|pwd)(\s*[=:]\s*)[^\s,;]+",
            r"\1\2[REDACTED]",
            message,
        )
        return category, message[:400]
    if isinstance(error, ProcessedPublicationError):
        return category, str(error)[:400]
    if isinstance(error, FileNotFoundError):
        return category, "A required input or output file was not found."
    return category, f"{category} occurred; exception details were withheld."


def _emit_event(
    logger: logging.Logger,
    *,
    run_id: str,
    step_name: str,
    status: str,
    message: str,
    duration_seconds: float | None = None,
    error_category: str | None = None,
    error_summary: str | None = None,
) -> None:
    event = {
        "run_id": run_id,
        "step_name": step_name,
        "status": status,
        "message": message,
    }
    if duration_seconds is not None:
        event["duration_seconds"] = round(duration_seconds, 3)
    if error_category:
        event["error_category"] = error_category
    if error_summary:
        event["error_summary"] = error_summary
    level = logging.ERROR if status == "failed" else logging.INFO
    logger.log(
        level,
        message,
        extra={"etl_event": event},
    )


def _new_step(run_id: str, step_name: str) -> dict:
    return {
        "run_id": run_id,
        "step_name": step_name,
        "status": "pending",
        "started_at": None,
        "ended_at": None,
        "duration_seconds": None,
        "error_category": None,
        "error_summary": None,
    }


def _run_step(
    summary: dict,
    logger: logging.Logger,
    step_name: str,
    operation: Callable[[], Any],
    *,
    warning_on_error: bool = False,
) -> tuple[bool, Any]:
    step = _new_step(summary["run_id"], step_name)
    step["started_at"] = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    try:
        result = operation()
    except Exception as error:
        step["status"] = "warning" if warning_on_error else "failed"
        category, safe_summary = _safe_error_summary(error)
        step["error_category"] = category
        step["error_summary"] = safe_summary
        result = None
        success = warning_on_error
        message = (
            "Optional monitoring step failed."
            if warning_on_error
            else "Step failed."
        )
    else:
        warnings = result.get("warnings", []) if isinstance(result, dict) else []
        step["status"] = "warning" if warnings else "success"
        if isinstance(result, dict):
            step["result"] = {
                key: value
                for key, value in result.items()
                if key not in {"warnings", "datasets"}
            }
        success = True
        message = (
            f"{len(warnings)} quality warning(s)."
            if warnings
            else "Step completed."
        )
    step["duration_seconds"] = round(time.perf_counter() - start, 3)
    step["ended_at"] = datetime.now(timezone.utc).isoformat()
    summary["steps"].append(step)
    _emit_event(
        logger,
        run_id=summary["run_id"],
        step_name=step_name,
        status=step["status"],
        message=message,
        duration_seconds=step["duration_seconds"],
        error_category=step["error_category"],
        error_summary=step["error_summary"],
    )
    return success, result if success else None


def _mark_skipped(
    summary: dict, logger: logging.Logger, step_name: str, reason: str
) -> None:
    step = _new_step(summary["run_id"], step_name)
    step["status"] = "skipped"
    step["skip_reason"] = reason
    summary["steps"].append(step)
    _emit_event(
        logger,
        run_id=summary["run_id"],
        step_name=step_name,
        status="skipped",
        message=reason,
    )


def _latest_successful_report(reports_dir: Path) -> dict | None:
    candidates = []
    for path in reports_dir.glob("etl_run_*.json"):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if report.get("status") in {"success", "success_with_warnings"}:
            candidates.append(report)
    return max(candidates, key=lambda report: report.get("started_at", ""), default=None)


def _row_count_warnings(
    current: dict,
    previous: dict | None,
    max_change_ratio: float,
) -> list[str]:
    if previous is None:
        return []
    previous_datasets = (
        previous.get("dataset_validation", {}).get("datasets", {})
    )
    warnings = []
    for name, result in current.get("datasets", {}).items():
        old = previous_datasets.get(name, {}).get("row_count")
        new = result["row_count"]
        if old is None or old == 0:
            continue
        change = abs(new - old) / old
        if change > max_change_ratio:
            warnings.append(
                f"{name} row count changed by {change:.1%} "
                f"({old} to {new}); threshold is {max_change_ratio:.1%}."
            )
    return warnings


def _source_freshness(
    latest_source_date: str | None,
    now: datetime,
    max_data_age_days: int,
) -> dict:
    if latest_source_date is None:
        return {
            "latest_source_date": None,
            "age_days": None,
            "warnings": ["No valid purchase date was found in the source orders."],
        }
    source_date = date.fromisoformat(latest_source_date)
    age_days = (now.date() - source_date).days
    warnings = []
    if age_days < 0:
        warnings.append("Latest source purchase date is in the future.")
    elif age_days > max_data_age_days:
        warnings.append(
            f"Latest source purchase date is {age_days} days old; "
            f"threshold is {max_data_age_days} days."
        )
    return {
        "latest_source_date": latest_source_date,
        "age_days": age_days,
        "warnings": warnings,
    }


def collect_model_artifact_snapshot(model_dir: Path) -> dict:
    """Hash production artifacts only; never load or modify pickle files."""
    snapshot = {}
    for filename in MODEL_ARTIFACT_FILENAMES:
        path = model_dir / filename
        if not path.is_file():
            snapshot[filename] = {"status": "missing"}
            continue
        digest = hashlib.sha256()
        with path.open("rb") as artifact:
            for block in iter(lambda: artifact.read(1024 * 1024), b""):
                digest.update(block)
        snapshot[filename] = {
            "status": "present",
            "sha256": digest.hexdigest(),
            "size_bytes": path.stat().st_size,
            "modified_at": datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc
            ).isoformat(),
        }
    return snapshot


def publish_processed_datasets(source_dir: Path, target_dir: Path) -> None:
    """Publish validated CSVs with per-file atomic replacement and rollback."""
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    filenames = [contract.filename for contract in PROCESSED_DATASETS]
    missing = [name for name in filenames if not (source_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Validated staging output is missing files: " + ", ".join(missing)
        )

    target_preexisted = target_dir.exists()
    target_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(
        tempfile.mkdtemp(prefix=".marketlens-etl-backup-", dir=target_dir.parent)
    )
    temporary_files: list[Path] = []
    backed_up: set[str] = set()
    installed: set[str] = set()
    preserve_backup = False
    try:
        for filename in filenames:
            destination = target_dir / filename
            file_handle, temporary_name = tempfile.mkstemp(
                prefix=f".{filename}.",
                suffix=".tmp",
                dir=target_dir,
            )
            os.close(file_handle)
            temporary = Path(temporary_name)
            temporary_files.append(temporary)
            shutil.copyfile(source_dir / filename, temporary)

            backup = backup_dir / filename
            if destination.exists():
                os.replace(destination, backup)
                backed_up.add(filename)
            os.replace(temporary, destination)
            installed.add(filename)
    except Exception as publication_error:
        rollback_errors = []
        for filename in reversed(filenames):
            destination = target_dir / filename
            backup = backup_dir / filename
            try:
                if filename in installed and destination.exists():
                    destination.unlink()
                if filename in backed_up and backup.exists():
                    os.replace(backup, destination)
            except OSError:
                rollback_errors.append(filename)
        if rollback_errors:
            preserve_backup = True
            raise ProcessedPublicationError(
                "Processed-file publication failed and rollback was incomplete; "
                f"recovery files were retained in {backup_dir}."
            ) from publication_error
        raise
    finally:
        for temporary in temporary_files:
            if temporary.exists():
                temporary.unlink()
        if not preserve_backup:
            shutil.rmtree(backup_dir)
            if not target_preexisted:
                try:
                    target_dir.rmdir()
                except OSError:
                    pass


def read_database_freshness(engine_factory: Callable[[], Any]) -> dict:
    """Read the newest order purchase date without making database changes."""
    engine = engine_factory()
    try:
        with engine.connect() as connection:
            latest = connection.execute(
                text(
                    "SELECT MAX(order_purchase_timestamp)::date "
                    "FROM orders"
                )
            ).scalar_one_or_none()
        return {
            "latest_database_purchase_date": (
                latest.isoformat() if latest is not None else None
            )
        }
    finally:
        dispose = getattr(engine, "dispose", None)
        if callable(dispose):
            dispose()


def _write_report(summary: dict, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"etl_run_{summary['run_id']}.json"
    temporary_path = report_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, report_path)

    history = sorted(
        reports_dir.glob("etl_run_*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for old_report in history[MAX_REPORT_HISTORY:]:
        old_report.unlink()
    return report_path


def run_pipeline(
    *,
    dry_run: bool = False,
    raw_path: Path = data_cleaning.DEFAULT_RAW_PATH,
    processed_path: Path = data_cleaning.DEFAULT_PROCESSED_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    model_dir: Path = PROJECT_ROOT / "models",
    max_row_change_ratio: float = DEFAULT_MAX_ROW_CHANGE_RATIO,
    max_null_rate: float = DEFAULT_MAX_NULL_RATE,
    max_data_age_days: int = DEFAULT_MAX_DATA_AGE_DAYS,
    cleaning_function: Callable[..., Any] | None = None,
    ingestion_function: Callable[..., Any] | None = None,
    engine_factory: Callable[[], Any] | None = None,
    now: datetime | None = None,
) -> dict:
    """Run validation, cleaning, ingestion, and reporting in dependency order."""
    if not 0 <= max_row_change_ratio:
        raise ValueError("max_row_change_ratio must be non-negative.")
    if not 0 <= max_null_rate <= 1:
        raise ValueError("max_null_rate must be between 0 and 1.")
    if max_data_age_days < 0:
        raise ValueError("max_data_age_days must be non-negative.")

    raw_path = Path(raw_path)
    processed_path = Path(processed_path)
    reports_dir = Path(reports_dir)
    model_dir = Path(model_dir)
    cleaning_function = cleaning_function or data_cleaning.run_cleaning_pipeline
    ingestion_function = ingestion_function or data_ingestion.ingest_data
    engine_factory = engine_factory or data_ingestion.get_db_engine
    now = now or datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    logger = configure_logging(reports_dir)
    previous_report = _latest_successful_report(reports_dir)

    summary = {
        "run_id": run_id,
        "started_at": now.isoformat(),
        "ended_at": None,
        "duration_seconds": None,
        "status": "running",
        "exit_code": 1,
        "dry_run": dry_run,
        "dataset_manifest": {
            "required_raw_files": [
                contract.filename for contract in RAW_DATASETS
            ],
            "optional_raw_files": [],
            "required_processed_files": [
                contract.filename for contract in PROCESSED_DATASETS
            ],
            "optional_processed_files": sorted(data_ingestion.OPTIONAL_FILES),
        },
        "thresholds": {
            "max_row_change_ratio": max_row_change_ratio,
            "max_null_rate": max_null_rate,
            "max_data_age_days": max_data_age_days,
        },
        "previous_successful_run": (
            previous_report.get("started_at") if previous_report else None
        ),
        "steps": [],
        "warnings": [],
        "dataset_validation": None,
        "ingestion_counts": None,
        "freshness": None,
        "database_freshness": None,
        "production_model_artifacts": {},
        "database_committed": False,
    }
    run_start = time.perf_counter()
    failure = False
    _emit_event(
        logger,
        run_id=run_id,
        step_name="pipeline",
        status="running",
        message="ETL run started.",
    )

    try:
        model_ok, model_snapshot_result = _run_step(
            summary,
            logger,
            "production_model_snapshot",
            lambda: {
                "artifacts": collect_model_artifact_snapshot(model_dir),
                "warnings": [],
            },
            warning_on_error=True,
        )
        if model_ok and model_snapshot_result is not None:
            snapshot = model_snapshot_result["artifacts"]
            summary["production_model_artifacts"] = snapshot
            missing_models = [
                name
                for name, values in snapshot.items()
                if values["status"] == "missing"
            ]
            if missing_models:
                warning = (
                    "Production model artifact(s) missing: "
                    + ", ".join(missing_models)
                )
                summary["warnings"].append(warning)
                summary["steps"][-1]["status"] = "warning"
                summary["steps"][-1]["result"]["warnings"] = [warning]
        else:
            summary["warnings"].append(
                "Production model artifact snapshot could not be completed."
            )

        raw_ok, raw_validation = _run_step(
            summary,
            logger,
            "raw_validation",
            lambda: validate_dataset_directory(
                raw_path, RAW_DATASETS, check_primary_keys=False
            ),
        )
        if raw_ok:
            raw_warnings = extract_null_rate_warnings(
                raw_validation, max_null_rate
            )
            raw_warnings.extend(raw_validation.get("warnings", []))
            summary["raw_validation"] = raw_validation
            summary["warnings"].extend(raw_warnings)
            summary["steps"][-1]["result"] = {
                "dataset_count": raw_validation["dataset_count"],
                "total_rows": raw_validation["total_rows"],
                "warnings": raw_warnings,
            }
            if raw_warnings:
                summary["steps"][-1]["status"] = "warning"
        else:
            failure = True
            raw_validation = None

        if not failure:
            with tempfile.TemporaryDirectory(prefix="marketlens-etl-") as temp_dir:
                staging_dir = Path(temp_dir)
                cleaning_ok, _ = _run_step(
                    summary,
                    logger,
                    "cleaning",
                    lambda: cleaning_function(
                        raw_path=raw_path,
                        processed_path=staging_dir,
                    ),
                )
                if not cleaning_ok:
                    failure = True

                if not failure:
                    processed_ok, processed_validation = _run_step(
                        summary,
                        logger,
                        "processed_validation",
                        lambda: validate_dataset_directory(
                            staging_dir,
                            PROCESSED_DATASETS,
                            check_primary_keys=True,
                        ),
                    )
                    if not processed_ok:
                        failure = True
                    else:
                        processed_validation["directory"] = "temporary_staging"
                        summary["dataset_validation"] = processed_validation
                        validation_warnings = extract_null_rate_warnings(
                            processed_validation, max_null_rate
                        )
                        validation_warnings.extend(
                            _row_count_warnings(
                                processed_validation,
                                previous_report.get("dataset_validation")
                                if previous_report
                                else None,
                                max_row_change_ratio,
                            )
                        )
                        summary["warnings"].extend(validation_warnings)
                        summary["steps"][-1]["result"][
                            "warnings"
                        ] = validation_warnings
                        summary["steps"][-1]["status"] = (
                            "warning" if validation_warnings else "success"
                        )
                        summary["steps"][-2]["result"] = {
                            "input_rows": raw_validation["total_rows"],
                            "output_rows": processed_validation["total_rows"],
                        }

                        source_date = (
                            raw_validation["datasets"]["orders"][
                                "latest_purchase_date"
                            ]
                            if raw_validation
                            else None
                        )
                        freshness_ok, freshness = _run_step(
                            summary,
                            logger,
                            "source_freshness",
                            lambda: _source_freshness(
                                source_date, now, max_data_age_days
                            ),
                        )
                        if freshness_ok:
                            summary["freshness"] = freshness
                            summary["warnings"].extend(freshness["warnings"])
                            if freshness["warnings"]:
                                summary["steps"][-1]["status"] = "warning"
                                summary["steps"][-1]["result"][
                                    "warnings"
                                ] = freshness["warnings"]

                if not failure and dry_run:
                    _mark_skipped(
                        summary,
                        logger,
                        "ingestion",
                        "Dry run: database ingestion was not attempted.",
                    )
                    _mark_skipped(
                        summary,
                        logger,
                        "database_freshness",
                        "Dry run: database freshness was not queried.",
                    )
                    _mark_skipped(
                        summary,
                        logger,
                        "publish_processed_datasets",
                        "Dry run: processed datasets were not published.",
                    )

                if not failure and not dry_run:
                    ingestion_ok, counts = _run_step(
                        summary,
                        logger,
                        "ingestion",
                        lambda: ingestion_function(staging_dir),
                    )
                    if not ingestion_ok:
                        failure = True
                    else:
                        summary["ingestion_counts"] = counts
                        summary["database_committed"] = True

                if not failure and not dry_run:
                    freshness_ok, database_freshness = _run_step(
                        summary,
                        logger,
                        "database_freshness",
                        lambda: read_database_freshness(engine_factory),
                        warning_on_error=True,
                    )
                    if freshness_ok:
                        if database_freshness is not None:
                            summary["database_freshness"] = database_freshness
                            database_date = database_freshness[
                                "latest_database_purchase_date"
                            ]
                            database_warnings = []
                            if database_date is None:
                                database_warnings.append(
                                    "Database orders table contains no purchase date."
                                )
                            elif source_date and database_date < source_date:
                                database_warnings.append(
                                    "Database latest purchase date is older than the "
                                    "validated source date."
                                )
                            summary["warnings"].extend(database_warnings)
                            if database_warnings:
                                summary["steps"][-1]["status"] = "warning"
                                summary["steps"][-1]["result"][
                                    "warnings"
                                ] = database_warnings
                    else:
                        summary["warnings"].append(
                            "Database freshness query failed after ingestion."
                        )

                if not failure and not dry_run:
                    publish_ok, _ = _run_step(
                        summary,
                        logger,
                        "publish_processed_datasets",
                        lambda: publish_processed_datasets(
                            staging_dir, processed_path
                        ),
                    )
                    if not publish_ok:
                        failure = True
        else:
            for step_name in (
                "cleaning",
                "processed_validation",
                "source_freshness",
                "ingestion",
                "database_freshness",
                "publish_processed_datasets",
            ):
                _mark_skipped(
                    summary,
                    logger,
                    step_name,
                    "A required earlier step failed.",
                )

    except Exception as error:
        failure = True
        category, safe_summary = _safe_error_summary(error)
        summary["orchestration_error"] = {
            "error_category": category,
            "error_summary": safe_summary,
        }
        _emit_event(
            logger,
            run_id=run_id,
            step_name="orchestration",
            status="failed",
            message="Pipeline orchestration failed.",
            error_category=category,
            error_summary=safe_summary,
        )
    finally:
        expected_steps = (
            "production_model_snapshot",
            "raw_validation",
            "cleaning",
            "processed_validation",
            "source_freshness",
            "ingestion",
            "database_freshness",
            "publish_processed_datasets",
        )
        recorded_steps = {
            step["step_name"] for step in summary["steps"]
        }
        for step_name in expected_steps:
            if step_name not in recorded_steps:
                _mark_skipped(
                    summary,
                    logger,
                    step_name,
                    "Step was not run because a prerequisite did not complete.",
                )
        summary["ended_at"] = datetime.now(timezone.utc).isoformat()
        summary["duration_seconds"] = round(time.perf_counter() - run_start, 3)
        if failure:
            summary["status"] = "failed"
            summary["exit_code"] = 1
        elif dry_run:
            summary["status"] = "dry_run_passed"
            summary["exit_code"] = 0
        elif summary["warnings"] or any(
            step["status"] == "warning" for step in summary["steps"]
        ):
            summary["status"] = "success_with_warnings"
            summary["exit_code"] = 0
        else:
            summary["status"] = "success"
            summary["exit_code"] = 0

        report_step = _new_step(run_id, "report")
        report_step["started_at"] = datetime.now(timezone.utc).isoformat()
        report_step["status"] = "success"
        report_step["ended_at"] = datetime.now(timezone.utc).isoformat()
        report_step["duration_seconds"] = 0.0
        summary["steps"].append(report_step)
        try:
            report_path = _write_report(summary, reports_dir)
            summary["report_path"] = str(report_path)
            _emit_event(
                logger,
                run_id=run_id,
                step_name="report",
                status="success",
                message=f"Run summary written to {report_path.name}.",
                duration_seconds=0.0,
            )
        except Exception as error:
            category, safe_summary = _safe_error_summary(error)
            report_step["status"] = "failed"
            report_step["error_category"] = category
            report_step["error_summary"] = safe_summary
            summary["status"] = "failed"
            summary["exit_code"] = 1
            summary["report_error"] = {
                "error_category": category,
                "error_summary": safe_summary,
            }
            _emit_event(
                logger,
                run_id=run_id,
                step_name="report",
                status="failed",
                message="Unable to write the machine-readable run summary.",
                error_category=category,
                error_summary=safe_summary,
            )
        for handler in logger.handlers:
            handler.flush()

    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate, clean, and safely upsert MarketLens datasets."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and clean into temporary staging; do not write to the DB "
        "or publish processed CSVs.",
    )
    parser.add_argument(
        "--max-row-change-ratio",
        type=float,
        default=DEFAULT_MAX_ROW_CHANGE_RATIO,
        help="Warn when a cleaned dataset row count changes by more than this "
        "fraction from the previous successful run.",
    )
    parser.add_argument(
        "--max-null-rate",
        type=float,
        default=DEFAULT_MAX_NULL_RATE,
        help="Warn when monitored columns exceed this null fraction.",
    )
    parser.add_argument(
        "--max-data-age-days",
        type=int,
        default=DEFAULT_MAX_DATA_AGE_DAYS,
        help="Warn when the latest source purchase date is older than this many "
        "days. Historical data is not rejected.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.max_row_change_ratio < 0:
        parser.error("--max-row-change-ratio must be non-negative.")
    if not 0 <= args.max_null_rate <= 1:
        parser.error("--max-null-rate must be between 0 and 1.")
    if args.max_data_age_days < 0:
        parser.error("--max-data-age-days must be non-negative.")
    summary = run_pipeline(
        dry_run=args.dry_run,
        max_row_change_ratio=args.max_row_change_ratio,
        max_null_rate=args.max_null_rate,
        max_data_age_days=args.max_data_age_days,
    )
    print(
        f"ETL run {summary['run_id']} finished with status "
        f"{summary['status']} (exit={summary['exit_code']})."
    )
    if summary.get("report_path"):
        print(f"Run report: {summary['report_path']}")
    return summary["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
