import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from python import artifact_cache
from python.export_model_metadata import export_metadata
from python.feature_engineering import (
    DAY_OF_WEEK_LABELS,
    FEATURE_COLUMNS,
    build_delay_feature_frame,
    engineer_order_features,
    postgres_day_of_week,
    validate_model_feature_compatibility,
)
from python.train_delay_model import (
    TRAINING_QUERY,
    evaluate_delay_model,
    fit_state_encoders,
    group_aware_train_test_split,
    train_delivery_delay_candidate,
)
from python.train_sentiment import (
    SENTIMENT_LABELS,
    evaluate_sentiment_candidate,
    map_sentiment_score,
    prepare_sentiment_data,
    train_sentiment_model,
)
from python.sentiment_artifacts import (
    SENTIMENT_MANIFEST_NAME,
    artifact_identity,
    sha256_file,
    write_sentiment_manifest,
)


def _synthetic_delay_frame(order_count=80):
    rows = []
    states = ("BA", "MG", "RJ", "SP")
    start = pd.Timestamp("2024-01-07")
    for order_number in range(order_count):
        order_id = f"order-{order_number:03d}"
        is_delayed = int(order_number % 4 == 0)
        purchase_timestamp = start + pd.Timedelta(days=order_number)
        for item_number in range(2):
            rows.append(
                {
                    "order_id": order_id,
                    "order_item_id": item_number + 1,
                    "price": 25.0 + order_number + item_number,
                    "freight_value": 5.0 + item_number,
                    "product_weight_g": 500.0 + order_number,
                    "product_length_cm": 10.0,
                    "product_height_cm": 12.0,
                    "product_width_cm": 8.0,
                    "customer_state": states[order_number % len(states)],
                    "seller_state": states[(order_number + 1) % len(states)],
                    "order_purchase_timestamp": purchase_timestamp,
                    "purchase_month": purchase_timestamp.month,
                    "purchase_dow": (purchase_timestamp.dayofweek + 1) % 7,
                    "is_delayed": is_delayed,
                }
            )
    return pd.DataFrame(rows)


def _synthetic_reviews(repeats=18):
    examples = {
        1: "terrible damaged awful item",
        2: "bad poor disappointing quality",
        3: "average ordinary acceptable product",
        4: "good useful satisfied purchase",
        5: "excellent wonderful perfect quality",
    }
    return pd.DataFrame(
        [
            {
                "order_id": f"order-{score}-{index}",
                "review_score": score,
                "review_comment_message": f"{text} batch{index}",
            }
            for score, text in examples.items()
            for index in range(repeats)
        ]
    )


def test_group_split_is_reproducible_disjoint_and_class_representative():
    frame = _synthetic_delay_frame()
    train_a, test_a, summary_a = group_aware_train_test_split(frame)
    train_b, test_b, summary_b = group_aware_train_test_split(frame)

    train_order_ids = set(train_a["order_id"])
    test_order_ids = set(test_a["order_id"])
    assert train_order_ids.isdisjoint(test_order_ids)
    assert train_order_ids.isdisjoint(set(test_a["order_id"]))
    assert train_a["order_id"].tolist() == train_b["order_id"].tolist()
    assert test_a["order_id"].tolist() == test_b["order_id"].tolist()
    assert summary_a == summary_b

    for split_name in ("train", "test"):
        distribution = summary_a[split_name]["target_distribution"]
        assert distribution["rows"]["on_time"] > 0
        assert distribution["rows"]["delayed"] > 0
        assert distribution["unique_orders_by_class"]["on_time"] >= 2
        assert distribution["unique_orders_by_class"]["delayed"] >= 2


def test_group_split_rejects_insufficient_or_inconsistent_order_targets():
    small = _synthetic_delay_frame(order_count=8)
    with pytest.raises(ValueError, match="at least 4 distinct orders"):
        group_aware_train_test_split(small)

    inconsistent = _synthetic_delay_frame()
    inconsistent.loc[0, "is_delayed"] = (
        1 - int(inconsistent.loc[0, "is_delayed"])
    )
    with pytest.raises(ValueError, match="exactly one delay target"):
        group_aware_train_test_split(inconsistent)


def test_grouped_candidate_training_writes_only_candidate_and_report(tmp_path):
    result = train_delivery_delay_candidate(
        _synthetic_delay_frame(),
        candidate_root=tmp_path / "candidate-models",
        report_root=tmp_path / "candidate-reports",
    )

    assert result["candidate_dir"].is_relative_to(tmp_path)
    assert result["report_path"].is_relative_to(tmp_path)
    assert (result["candidate_dir"] / "delivery_delay_model.pkl").is_file()
    assert (result["candidate_dir"] / "le_customer_state.pkl").is_file()
    assert (result["candidate_dir"] / "le_seller_state.pkl").is_file()
    assert (result["candidate_dir"] / "model_metadata.json").is_file()

    report = json.loads(result["report_path"].read_text(encoding="utf-8"))
    assert report["delayed_class"] == 1
    assert "GroupShuffleSplit" in report["split_strategy"]
    assert report["feature_columns"] == FEATURE_COLUMNS
    assert report["split"]["train"]["unique_orders"] > 0
    assert report["split"]["test"]["unique_orders"] > 0
    assert len(report["confusion_matrix"]) == 2
    assert report["historical_reference"]["metrics"]["roc_auc"] == 0.7639
    assert result["model"].feature_names_in_.tolist() == FEATURE_COLUMNS


def test_saved_delay_candidate_metadata_matches_model_and_report(tmp_path):
    result = train_delivery_delay_candidate(
        _synthetic_delay_frame(),
        candidate_root=tmp_path / "candidates",
        report_root=tmp_path / "reports",
    )
    candidate_dir = result["candidate_dir"]
    metadata = json.loads(
        (candidate_dir / "model_metadata.json").read_text(encoding="utf-8")
    )
    model = joblib.load(candidate_dir / "delivery_delay_model.pkl")
    report_path = result["report_path"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    estimator_configuration = {
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "random_state": model.random_state,
        "n_jobs": model.n_jobs,
        "class_weight": model.class_weight,
    }

    assert metadata["model_type"] == (
        f"{type(model).__module__}.{type(model).__name__}"
    )
    assert metadata["estimator_configuration"] == estimator_configuration
    assert metadata["training_configuration"]["estimator"] == estimator_configuration
    assert metadata["feature_columns"] == FEATURE_COLUMNS
    assert metadata["feature_names"] == FEATURE_COLUMNS
    assert metadata["feature_order"] == FEATURE_COLUMNS
    assert model.feature_names_in_.tolist() == FEATURE_COLUMNS
    assert metadata["random_seed"] == report["random_seed"] == 42
    assert metadata["split_method"] == report["split_strategy"]
    assert metadata["grouping_column"] == "order_id"
    assert metadata["training_configuration"]["grouping_column"] == "order_id"
    assert metadata["training_configuration"]["splitter"] == (
        "sklearn.model_selection.GroupShuffleSplit"
    )
    assert metadata["training_configuration"]["split_draws"] == 256
    assert metadata["training_configuration"]["test_size"] == 0.2
    assert metadata["training_configuration"]["target_column"] == "is_delayed"
    assert metadata["training_configuration"]["state_encoder_fit_scope"] == (
        "training partition only"
    )
    assert metadata["training_configuration"]["feature_builder"] == (
        "build_delay_feature_frame"
    )
    assert metadata["train_records"] == report["split"]["train"]["rows"]
    assert metadata["test_records"] == report["split"]["test"]["rows"]
    assert metadata["train_orders"] == report["split"]["train"]["unique_orders"]
    assert metadata["test_orders"] == report["split"]["test"]["unique_orders"]
    assert metadata["split"] == {
        "train_rows": report["split"]["train"]["rows"],
        "test_rows": report["split"]["test"]["rows"],
        "train_unique_orders": report["split"]["train"]["unique_orders"],
        "test_unique_orders": report["split"]["test"]["unique_orders"],
    }
    assert metadata["metrics"]["accuracy"] == report["accuracy"]
    assert metadata["metrics"]["roc_auc"] == report["roc_auc"]
    assert metadata["metrics"]["delayed_precision"] == (
        report["delayed_class_metrics"]["precision"]
    )
    assert metadata["metrics"]["delayed_recall"] == (
        report["delayed_class_metrics"]["recall"]
    )
    assert metadata["metrics"]["delayed_f1"] == report["delayed_class_metrics"]["f1"]
    assert metadata["package_versions"] == {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }
    assert metadata["package_versions_scope"] == (
        "Versions observed at candidate training runtime."
    )
    candidate_timestamp = datetime.strptime(
        candidate_dir.name.split("_", maxsplit=1)[0], "%Y%m%dT%H%M%SZ"
    ).replace(tzinfo=timezone.utc)
    assert metadata["candidate_creation_timestamp_utc"] == (
        candidate_timestamp.isoformat().replace("+00:00", "Z")
    )
    assert metadata["candidate_creation_timestamp_source"] == (
        "UTC timestamp encoded in candidate run ID; second precision."
    )
    assert metadata["evaluation_report_filename"] == report_path.name


def test_postgres_day_of_week_convention_for_all_weekdays():
    sunday = pd.Timestamp("2024-01-07")
    for expected_day in range(7):
        date = sunday + pd.Timedelta(days=expected_day)
        assert postgres_day_of_week(date) == expected_day
        engineered = engineer_order_features(
            pd.DataFrame(
                {
                    "order_purchase_timestamp": [date],
                    "purchase_month": [date.month],
                    "purchase_dow": [expected_day],
                }
            ),
            verbose=False,
        )
        assert int(engineered.loc[0, "purchase_dow"]) == expected_day
        assert DAY_OF_WEEK_LABELS[expected_day].startswith(
            date.day_name()
        )
    assert "EXTRACT(DOW FROM o.order_purchase_timestamp)" in TRAINING_QUERY


def test_training_api_and_dashboard_share_feature_schema_and_encoding():
    frame = _synthetic_delay_frame()
    train_df, _, _ = group_aware_train_test_split(frame)
    customer_encoder, seller_encoder = fit_state_encoders(train_df)
    training_record = train_df.iloc[[0]].copy()
    training_features = build_delay_feature_frame(
        training_record, customer_encoder, seller_encoder
    )

    prediction_record = training_record.drop(
        columns=["order_id", "order_item_id", "is_delayed"]
    )
    api_features = build_delay_feature_frame(
        prediction_record, customer_encoder, seller_encoder
    )
    dashboard_features = build_delay_feature_frame(
        prediction_record, customer_encoder, seller_encoder
    )

    assert training_features.columns.tolist() == FEATURE_COLUMNS
    assert training_features.equals(api_features)
    assert api_features.equals(dashboard_features)
    assert all(dtype == "float64" for dtype in training_features.dtypes.astype(str))
    assert "order_id" not in training_features
    assert "is_delayed" not in training_features
    assert not {"order_id", "is_delayed"}.intersection(FEATURE_COLUMNS)

    unseen_state = prediction_record.copy()
    unseen_state["customer_state"] = "ZZ"
    unknown_features = build_delay_feature_frame(
        unseen_state, customer_encoder, seller_encoder
    )
    assert unknown_features.loc[0, "customer_state_enc"] == -1


def test_model_feature_compatibility_checks_names_and_order():
    class CompatibleModel:
        feature_names_in_ = FEATURE_COLUMNS
        n_features_in_ = len(FEATURE_COLUMNS)

    class IncompatibleModel:
        feature_names_in_ = list(reversed(FEATURE_COLUMNS))
        n_features_in_ = len(FEATURE_COLUMNS)

    validate_model_feature_compatibility(CompatibleModel())
    with pytest.raises(ValueError, match="feature names/order"):
        validate_model_feature_compatibility(IncompatibleModel())


def test_delay_evaluation_handles_roc_auc_without_two_test_classes():
    class FixedBinaryModel:
        classes_ = (0, 1)

        def predict(self, features):
            return [0] * len(features)

        def predict_proba(self, features):
            return [[0.8, 0.2] for _ in range(len(features))]

    metrics = evaluate_delay_model(
        FixedBinaryModel(),
        pd.DataFrame({"one_feature": [1.0, 2.0]}),
        pd.Series([0, 0]),
    )
    assert metrics["roc_auc"] is None


def test_legacy_metadata_exporter_refuses_to_touch_production_metadata():
    with pytest.raises(RuntimeError, match="overwrites protected production metadata"):
        export_metadata()


def test_sentiment_mapping_preprocessing_and_macro_evaluation():
    assert [map_sentiment_score(score) for score in range(1, 6)] == [
        "Negative",
        "Negative",
        "Neutral",
        "Positive",
        "Positive",
    ]
    assert map_sentiment_score(None) is None

    frame = pd.concat(
        [
            _synthetic_reviews(),
            pd.DataFrame(
                [
                    {"review_score": 5, "review_comment_message": "  "},
                    {"review_score": 8, "review_comment_message": "invalid score"},
                    {"review_score": None, "review_comment_message": "missing score"},
                ]
            ),
        ],
        ignore_index=True,
    )
    texts, labels = prepare_sentiment_data(frame)
    assert len(texts) == 90
    assert set(labels.unique()) == set(SENTIMENT_LABELS)

    model_a, vectorizer_a, report_a = evaluate_sentiment_candidate(frame)
    model_b, vectorizer_b, report_b = evaluate_sentiment_candidate(frame)
    assert report_a["metrics"]["confusion_matrix"] == report_b["metrics"]["confusion_matrix"]
    assert report_a["metrics"]["f1_macro"] == report_b["metrics"]["f1_macro"]
    assert set(model_a.classes_) == set(SENTIMENT_LABELS)
    assert set(model_b.classes_) == set(SENTIMENT_LABELS)
    assert len(vectorizer_a.vocabulary_) > 0
    assert len(vectorizer_b.vocabulary_) > 0
    assert report_a["class_distribution"]["all_valid_reviews"]["Positive"] == 36
    assert report_a["split_strategy"].startswith("Fixed-seed GroupShuffleSplit")
    assert "calibrated guarantees" in " ".join(report_a["limitations"])
    assert report_a["split"]["order_overlap_count"] == 0


def test_sentiment_order_group_split_is_disjoint_and_reproducible():
    frame = _synthetic_reviews()
    frame["order_id"] = [f"shared-order-{index // 2}" for index in range(len(frame))]

    _, _, report_a = evaluate_sentiment_candidate(frame)
    _, _, report_b = evaluate_sentiment_candidate(frame)

    split_a = report_a["split"]
    split_b = report_b["split"]
    assert split_a == split_b
    assert split_a["order_grouped"] is True
    assert split_a["order_overlap_count"] == 0
    assert split_a["train_unique_orders"] + split_a["test_unique_orders"] == frame[
        "order_id"
    ].nunique()
    assert all(
        count > 0 for count in split_a["class_distribution"]["test"].values()
    )
    assert sum(split_a["class_distribution"]["test"].values()) == split_a["test_rows"]


def test_sentiment_split_without_order_id_reports_limitation():
    frame = _synthetic_reviews().drop(columns="order_id")

    _, _, report = evaluate_sentiment_candidate(frame)

    assert report["split"]["order_grouped"] is False
    assert report["split"]["order_overlap_count"] is None
    assert "order_id is unavailable" in " ".join(report["limitations"])


def test_grouped_sentiment_split_reports_infeasible_class_coverage():
    frame = pd.DataFrame(
        [
            {
                "order_id": f"{label}-order",
                "review_score": score,
                "review_comment_message": f"{label} review {index}",
            }
            for label, score in (("negative", 1), ("neutral", 3), ("positive", 5))
            for index in range(2)
        ]
    )

    _, _, report = evaluate_sentiment_candidate(frame)

    assert report["split"]["order_grouped"] is True
    assert report["split"]["order_overlap_count"] == 0
    assert any(
        "No sampled grouped split placed every sentiment class" in item
        for item in report["limitations"]
    )
    assert "class_distribution" in report["split"]


def test_sentiment_candidate_report_is_valid_json_and_separate(tmp_path):
    report_path = tmp_path / "reports" / "sentiment_evaluation.json"
    result = train_sentiment_model(
        _synthetic_reviews(),
        candidate_root=tmp_path / "candidate-models",
        report_path=report_path,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert result["candidate_dir"].is_relative_to(tmp_path)
    assert report["candidate_run_id"]
    assert report["random_seed"] == 42
    assert set(report["metrics"]["per_class"]) == set(SENTIMENT_LABELS)
    assert len(report["metrics"]["confusion_matrix"]) == 3
    assert (result["candidate_dir"] / "sentiment_model.pkl").is_file()
    assert (result["candidate_dir"] / "tfidf_vectorizer.pkl").is_file()
    assert result["manifest_path"].name == SENTIMENT_MANIFEST_NAME
    assert result["manifest_path"].is_file()
    assert "review_comment_message" not in report


class _DummySentimentModel:
    classes_ = ("Negative", "Neutral", "Positive")
    n_features_in_ = 2

    def __init__(self, version):
        self.version = version

    def predict(self, features):
        return ["Positive"] * len(features)

    def predict_proba(self, features):
        return [[0.1, 0.2, 0.7] for _ in range(len(features))]

    def get_params(self, deep=False):
        del deep
        return {"version": self.version}


class _DummyVectorizer:
    vocabulary_ = {"alpha": 0, "beta": 1}

    def __init__(self, version):
        self.version = version

    def transform(self, texts):
        return texts


    def get_params(self, deep=False):
        del deep
        return {"version": self.version}


def _write_dummy_bundle(
    directory: Path,
    model: _DummySentimentModel,
    vectorizer: _DummyVectorizer,
    overwrite_manifest=False,
):
    model_path = directory / "sentiment_model.pkl"
    vectorizer_path = directory / "tfidf_vectorizer.pkl"
    manifest_path = directory / SENTIMENT_MANIFEST_NAME
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    write_sentiment_manifest(
        manifest_path,
        model,
        vectorizer,
        model_path,
        vectorizer_path,
        training_context={"test_bundle": True},
        overwrite=overwrite_manifest,
    )
    return model_path, vectorizer_path, manifest_path


def test_sentiment_cache_invalidates_for_either_artifact(tmp_path):
    model_path, vectorizer_path, manifest_path = _write_dummy_bundle(
        tmp_path, _DummySentimentModel(1), _DummyVectorizer(1)
    )
    initial_model_identity = artifact_identity(model_path)
    initial_vectorizer_identity = artifact_identity(vectorizer_path)
    artifact_cache._load_sentiment_artifacts.clear()
    try:
        first_model, first_vectorizer = artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )
        assert first_model.version == 1
        assert first_vectorizer.version == 1

        stat = model_path.stat()
        joblib.dump(_DummySentimentModel(2), model_path)
        os.utime(model_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert artifact_identity(model_path)[1] != initial_model_identity[1]
        write_sentiment_manifest(
            manifest_path,
            _DummySentimentModel(2),
            first_vectorizer,
            model_path,
            vectorizer_path,
            training_context={"test_bundle": True},
            overwrite=True,
        )
        second_model, second_vectorizer = artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )
        assert second_model.version == 2
        assert second_vectorizer.version == 1

        stat = vectorizer_path.stat()
        joblib.dump(_DummyVectorizer(2), vectorizer_path)
        os.utime(vectorizer_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert artifact_identity(vectorizer_path)[1] != initial_vectorizer_identity[1]
        write_sentiment_manifest(
            manifest_path,
            second_model,
            _DummyVectorizer(2),
            model_path,
            vectorizer_path,
            training_context={"test_bundle": True},
            overwrite=True,
        )
        third_model, third_vectorizer = artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )
        assert third_model.version == 2
        assert third_vectorizer.version == 2
    finally:
        artifact_cache._load_sentiment_artifacts.clear()


def test_matching_sentiment_manifest_loads_and_records_identities(tmp_path):
    model_path, vectorizer_path, manifest_path = _write_dummy_bundle(
        tmp_path, _DummySentimentModel(1), _DummyVectorizer(1)
    )
    artifact_cache._load_sentiment_artifacts.clear()
    try:
        model, vectorizer = artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )
    finally:
        artifact_cache._load_sentiment_artifacts.clear()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert model.version == 1
    assert len(vectorizer.vocabulary_) == model.n_features_in_
    assert manifest["artifacts"]["model"]["sha256"] == sha256_file(model_path)
    assert manifest["artifacts"]["vectorizer"]["sha256"] == sha256_file(
        vectorizer_path
    )
    assert manifest["feature_dimensions"] == {
        "classifier_input": 2,
        "vectorizer_output": 2,
    }
    assert manifest["class_labels"] == list(SENTIMENT_LABELS)
    assert manifest["training_configuration"]["context"]["test_bundle"] is True
    assert manifest["package_versions"]["scikit-learn"]


@pytest.mark.parametrize(
    ("role", "expected_error"),
    [
        ("model", "model SHA-256"),
        ("vectorizer", "vectorizer SHA-256"),
    ],
)
def test_sentiment_loader_rejects_artifact_hash_mismatch(
    tmp_path, role, expected_error
):
    model_path, vectorizer_path, manifest_path = _write_dummy_bundle(
        tmp_path, _DummySentimentModel(1), _DummyVectorizer(1)
    )
    path = model_path if role == "model" else vectorizer_path
    replacement = (
        _DummySentimentModel(2) if role == "model" else _DummyVectorizer(2)
    )
    joblib.dump(replacement, path)

    with pytest.raises(ValueError, match=expected_error):
        artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )


def test_sentiment_loader_reports_missing_and_invalid_manifests(tmp_path):
    model_path, vectorizer_path, manifest_path = _write_dummy_bundle(
        tmp_path, _DummySentimentModel(1), _DummyVectorizer(1)
    )
    manifest_path.unlink()
    with pytest.raises(FileNotFoundError, match="Required sentiment artifact"):
        artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )

    manifest_path.write_text("{invalid-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid sentiment artifact manifest"):
        artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )

    manifest_path.write_text(
        json.dumps({"manifest_version": 999}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported or invalid sentiment manifest"):
        artifact_cache.load_cached_sentiment_artifacts(
            model_path, vectorizer_path, manifest_path
        )
