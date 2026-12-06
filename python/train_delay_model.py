"""Train and evaluate an experimental delivery-delay model candidate."""

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sqlalchemy import text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from db_connection import get_db_engine
from feature_engineering import (
    FEATURE_COLUMNS,
    GROUP_COLUMN,
    TARGET_COLUMN,
    build_delay_feature_frame,
    engineer_order_features,
)

PROJECT_ROOT = CURRENT_DIR.parent
DEFAULT_CANDIDATE_ROOT = PROJECT_ROOT / "models" / "candidates" / "delivery_delay"
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "reports" / "delivery_delay_candidates"
RANDOM_SEED = 42
TEST_SIZE = 0.2
SPLIT_DRAWS = 256
MIN_GROUPS_PER_CLASS_PER_SPLIT = 2
HISTORICAL_METRICS = {
    "roc_auc": 0.7639,
    "accuracy": 0.8513,
    "delayed_precision": 0.2617,
    "delayed_recall": 0.4836,
}

TRAINING_QUERY = """
SELECT
    o.order_id,
    oi.price,
    oi.freight_value,
    p.product_weight_g,
    p.product_length_cm,
    p.product_height_cm,
    p.product_width_cm,
    c.customer_state,
    s.seller_state,
    o.order_purchase_timestamp,
    EXTRACT(MONTH FROM o.order_purchase_timestamp) AS purchase_month,
    EXTRACT(DOW FROM o.order_purchase_timestamp) AS purchase_dow,
    CASE
        WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date THEN 1
        ELSE 0
    END AS is_delayed
FROM orders o
JOIN order_items oi ON o.order_id = oi.order_id
JOIN products p ON oi.product_id = p.product_id
JOIN customers c ON o.customer_id = c.customer_id
JOIN sellers s ON oi.seller_id = s.seller_id
WHERE o.order_status = 'delivered'
  AND o.order_delivered_customer_date IS NOT NULL
  AND o.order_estimated_delivery_date IS NOT NULL
  AND p.product_weight_g IS NOT NULL
ORDER BY o.order_id, oi.order_item_id;
"""


def _class_distribution(frame: pd.DataFrame) -> dict:
    row_counts = frame[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    row_proportions = row_counts / max(len(frame), 1)
    group_targets = frame.groupby(GROUP_COLUMN)[TARGET_COLUMN].first()
    group_counts = group_targets.value_counts().reindex([0, 1], fill_value=0)
    return {
        "rows": {
            "on_time": int(row_counts.loc[0]),
            "delayed": int(row_counts.loc[1]),
        },
        "row_proportions": {
            "on_time": float(row_proportions.loc[0]),
            "delayed": float(row_proportions.loc[1]),
        },
        "unique_orders_by_class": {
            "on_time": int(group_counts.loc[0]),
            "delayed": int(group_counts.loc[1]),
        },
    }


def _split_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    return {
        "train": {
            "rows": int(len(train_df)),
            "unique_orders": int(train_df[GROUP_COLUMN].nunique()),
            "target_distribution": _class_distribution(train_df),
        },
        "test": {
            "rows": int(len(test_df)),
            "unique_orders": int(test_df[GROUP_COLUMN].nunique()),
            "target_distribution": _class_distribution(test_df),
        },
    }


def group_aware_train_test_split(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_seed: int = RANDOM_SEED,
    min_groups_per_class: int = MIN_GROUPS_PER_CLASS_PER_SPLIT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Choose a group-disjoint holdout, balancing class proportions by row count.

    Fixed-seed GroupShuffleSplit is sampled repeatedly because order groups vary
    in item count; the selected holdout best approximates the requested row and
    class proportions while keeping every order wholly in one partition.
    """
    required = {GROUP_COLUMN, TARGET_COLUMN}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Grouped split is missing required columns: {missing}")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if frame[GROUP_COLUMN].isna().any() or frame[TARGET_COLUMN].isna().any():
        raise ValueError("Order IDs and delay targets must not be missing.")

    working = frame.copy()
    working[TARGET_COLUMN] = pd.to_numeric(
        working[TARGET_COLUMN], errors="raise"
    ).astype(int)
    if not set(working[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("The delay target must contain only class 0 and class 1.")

    group_target_counts = working.groupby(GROUP_COLUMN)[TARGET_COLUMN].nunique()
    if (group_target_counts != 1).any():
        raise ValueError("Each order_id must map to exactly one delay target.")

    group_targets = working.groupby(GROUP_COLUMN)[TARGET_COLUMN].first()
    overall_groups = group_targets.value_counts().reindex([0, 1], fill_value=0)
    required_groups = min_groups_per_class * 2
    if (overall_groups < required_groups).any():
        raise ValueError(
            "A grouped evaluation requires at least "
            f"{required_groups} distinct orders for each target class; found "
            f"on_time={int(overall_groups.loc[0])}, "
            f"delayed={int(overall_groups.loc[1])}."
        )

    splitter = GroupShuffleSplit(
        n_splits=SPLIT_DRAWS,
        test_size=test_size,
        random_state=random_seed,
    )
    best_split = None
    best_score = None
    labels = working[TARGET_COLUMN].to_numpy()
    groups = working[GROUP_COLUMN].to_numpy()
    overall_proportions = working[TARGET_COLUMN].value_counts(
        normalize=True
    ).reindex([0, 1], fill_value=0)

    for train_indices, test_indices in splitter.split(working, labels, groups):
        train_df = working.iloc[train_indices]
        test_df = working.iloc[test_indices]
        train_group_counts = _class_distribution(train_df)["unique_orders_by_class"]
        test_group_counts = _class_distribution(test_df)["unique_orders_by_class"]
        if any(
            train_group_counts[class_name] < min_groups_per_class
            or test_group_counts[class_name] < min_groups_per_class
            for class_name in ("on_time", "delayed")
        ):
            continue

        test_proportions = test_df[TARGET_COLUMN].value_counts(
            normalize=True
        ).reindex([0, 1], fill_value=0)
        proportion_error = sum(
            abs(float(test_proportions.loc[label] - overall_proportions.loc[label]))
            for label in (0, 1)
        )
        score = (
            abs(len(test_df) / len(working) - test_size) + proportion_error,
            abs(
                test_df[GROUP_COLUMN].nunique() / working[GROUP_COLUMN].nunique()
                - test_size
            ),
        )
        if best_score is None or score < best_score:
            best_split = (train_df, test_df)
            best_score = score

    if best_split is None:
        raise ValueError(
            "Could not form a group-disjoint train/test split with at least "
            f"{min_groups_per_class} distinct orders per class in each split. "
            "No row-wise fallback is permitted."
        )

    train_df, test_df = best_split
    train_order_ids = set(train_df[GROUP_COLUMN])
    test_order_ids = set(test_df[GROUP_COLUMN])
    assert train_order_ids.isdisjoint(test_order_ids)
    return (
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        _split_summary(train_df, test_df),
    )


def fit_state_encoders(train_df: pd.DataFrame) -> tuple[LabelEncoder, LabelEncoder]:
    """Fit state encoders only from the training partition."""
    encoders = []
    for column in ("customer_state", "seller_state"):
        if column not in train_df:
            raise ValueError(f"Training data is missing {column!r}.")
        states = (
            train_df[column]
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
            .unique()
        )
        if len(states) == 0:
            raise ValueError(f"No training values are available for {column!r}.")
        encoder = LabelEncoder()
        encoder.fit(states)
        encoders.append(encoder)
    return encoders[0], encoders[1]


def evaluate_delay_model(model, features: pd.DataFrame, target: pd.Series) -> dict:
    predictions = model.predict(features)
    class_values = list(model.classes_)
    if 1 not in class_values:
        raise ValueError("The fitted candidate model has no delayed class (1).")
    delayed_index = class_values.index(1)
    probabilities = np.asarray(model.predict_proba(features))[:, delayed_index]
    target_values = np.asarray(target, dtype=int)

    report = classification_report(
        target_values,
        predictions,
        labels=[0, 1],
        target_names=["On Time", "Delayed"],
        output_dict=True,
        zero_division=0,
    )
    delayed_precision, delayed_recall, delayed_f1, _ = (
        precision_recall_fscore_support(
            target_values,
            predictions,
            labels=[1],
            average=None,
            zero_division=0,
        )
    )
    roc_auc = None
    if len(np.unique(target_values)) == 2:
        roc_auc = float(roc_auc_score(target_values, probabilities))

    return {
        "accuracy": float(accuracy_score(target_values, predictions)),
        "delayed_class": 1,
        "delayed_class_metrics": {
            "precision": float(delayed_precision[0]),
            "recall": float(delayed_recall[0]),
            "f1": float(delayed_f1[0]),
        },
        "roc_auc": roc_auc,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            target_values, predictions, labels=[0, 1]
        ).tolist(),
    }


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{uuid4().hex[:8]}"


def train_delivery_delay_candidate(
    frame: pd.DataFrame,
    candidate_root: Path = DEFAULT_CANDIDATE_ROOT,
    report_root: Path = DEFAULT_REPORT_ROOT,
) -> dict:
    """Fit, evaluate, and persist a new candidate without touching production."""
    prepared = engineer_order_features(frame.copy(), verbose=False)
    train_df, test_df, split = group_aware_train_test_split(prepared)

    customer_encoder, seller_encoder = fit_state_encoders(train_df)
    train_features = build_delay_feature_frame(
        train_df, customer_encoder, seller_encoder
    )
    test_features = build_delay_feature_frame(test_df, customer_encoder, seller_encoder)
    if list(train_features.columns) != FEATURE_COLUMNS:
        raise RuntimeError("Training feature order does not match the model contract.")
    if list(test_features.columns) != FEATURE_COLUMNS:
        raise RuntimeError("Test feature order does not match the model contract.")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(train_features, train_df[TARGET_COLUMN].astype(int))
    evaluation = evaluate_delay_model(
        model, test_features, test_df[TARGET_COLUMN].astype(int)
    )
    evaluation["split"] = split
    evaluation["split_strategy"] = (
        "Fixed-seed GroupShuffleSplit candidate draws; selected by holdout size "
        "and target-proportion error, with order_id held intact."
    )
    evaluation["random_seed"] = RANDOM_SEED
    evaluation["test_size_target"] = TEST_SIZE
    evaluation["feature_columns"] = FEATURE_COLUMNS
    evaluation["historical_reference"] = {
        "metrics": HISTORICAL_METRICS,
        "methodology": (
            "Historical values came from the legacy row-wise stratified split. "
            "They are not directly comparable with this order-grouped holdout."
        ),
    }
    evaluation["evaluation_timestamp_utc"] = datetime.now(
        timezone.utc
    ).isoformat()

    run_id = _new_run_id()
    candidate_dir = Path(candidate_root) / run_id
    candidate_dir.mkdir(parents=True, exist_ok=False)
    report_dir = Path(report_root)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"delivery_delay_candidate_{run_id}.json"

    estimator_configuration = {
        "n_estimators": model.n_estimators,
        "max_depth": model.max_depth,
        "random_state": model.random_state,
        "n_jobs": model.n_jobs,
        "class_weight": model.class_weight,
    }
    candidate_created_at = datetime.strptime(
        run_id.split("_", maxsplit=1)[0], "%Y%m%dT%H%M%SZ"
    ).replace(tzinfo=timezone.utc)
    training_configuration = {
        "estimator": estimator_configuration,
        "splitter": "sklearn.model_selection.GroupShuffleSplit",
        "split_draws": SPLIT_DRAWS,
        "test_size": TEST_SIZE,
        "grouping_column": GROUP_COLUMN,
        "target_column": TARGET_COLUMN,
        "state_encoder_fit_scope": "training partition only",
        "feature_builder": build_delay_feature_frame.__name__,
    }
    feature_importances = {
        name: float(value)
        for name, value in zip(FEATURE_COLUMNS, model.feature_importances_)
    }
    candidate_metadata = {
        "model_name": "RandomForestDeliveryDelayClassifier",
        "model_version": f"candidate-{run_id}",
        "training_status": "experimental_candidate",
        "target": "is_delayed (1 = delayed, 0 = on time)",
        "model_type": f"{type(model).__module__}.{type(model).__name__}",
        "estimator_configuration": estimator_configuration,
        "feature_columns": FEATURE_COLUMNS,
        "feature_names": FEATURE_COLUMNS,
        "feature_order": FEATURE_COLUMNS,
        "training_configuration": training_configuration,
        "random_seed": RANDOM_SEED,
        "split_method": evaluation["split_strategy"],
        "grouping_column": GROUP_COLUMN,
        "feature_importances": feature_importances,
        "metrics": {
            "roc_auc": evaluation["roc_auc"],
            "accuracy": evaluation["accuracy"],
            "on_time_f1": evaluation["classification_report"]["On Time"]["f1-score"],
            "delayed_precision": evaluation["delayed_class_metrics"]["precision"],
            "delayed_recall": evaluation["delayed_class_metrics"]["recall"],
            "delayed_f1": evaluation["delayed_class_metrics"]["f1"],
        },
        "train_records": split["train"]["rows"],
        "test_records": split["test"]["rows"],
        "train_orders": split["train"]["unique_orders"],
        "test_orders": split["test"]["unique_orders"],
        "split": {
            "train_rows": split["train"]["rows"],
            "test_rows": split["test"]["rows"],
            "train_unique_orders": split["train"]["unique_orders"],
            "test_unique_orders": split["test"]["unique_orders"],
        },
        "package_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "package_versions_scope": "Versions observed at candidate training runtime.",
        "candidate_creation_timestamp_utc": candidate_created_at.isoformat().replace(
            "+00:00", "Z"
        ),
        "candidate_creation_timestamp_source": (
            "UTC timestamp encoded in candidate run ID; second precision."
        ),
        "evaluation_report_filename": report_path.name,
    }

    joblib.dump(model, candidate_dir / "delivery_delay_model.pkl")
    joblib.dump(customer_encoder, candidate_dir / "le_customer_state.pkl")
    joblib.dump(seller_encoder, candidate_dir / "le_seller_state.pkl")
    with (candidate_dir / "model_metadata.json").open("x", encoding="utf-8") as stream:
        json.dump(candidate_metadata, stream, indent=2, allow_nan=False)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(evaluation, stream, indent=2, allow_nan=False)

    print(
        "[CANDIDATE] "
        f"train_rows={split['train']['rows']}, "
        f"train_orders={split['train']['unique_orders']}, "
        f"test_rows={split['test']['rows']}, "
        f"test_orders={split['test']['unique_orders']}"
    )
    print(json.dumps(split, indent=2))
    print(f"[CANDIDATE] Artifacts: {candidate_dir}")
    print(f"[CANDIDATE] Evaluation report: {report_path}")
    print("[CANDIDATE] Production artifacts were not modified or promoted.")
    return {
        "model": model,
        "customer_encoder": customer_encoder,
        "seller_encoder": seller_encoder,
        "evaluation": evaluation,
        "candidate_dir": candidate_dir,
        "report_path": report_path,
    }


def train_delivery_delay_model() -> dict:
    """Fetch the existing SQL training dataset and save only a candidate."""
    print("[ML] Connecting to the configured PostgreSQL database for candidate data...")
    engine = get_db_engine()
    with engine.connect() as connection:
        frame = pd.read_sql_query(text(TRAINING_QUERY), connection)
    print(f"[ML] Extracted {len(frame):,} item-level records.")
    return train_delivery_delay_candidate(frame)


if __name__ == "__main__":
    train_delivery_delay_model()
