"""Evaluate sentiment candidates without replacing production model artifacts."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from db_connection import get_db_engine
from sentiment_artifacts import SENTIMENT_MANIFEST_NAME, write_sentiment_manifest

PROJECT_ROOT = CURRENT_DIR.parent
SENTIMENT_LABELS = ("Negative", "Neutral", "Positive")
RANDOM_SEED = 42
TEST_SIZE = 0.2
DEFAULT_CANDIDATE_ROOT = PROJECT_ROOT / "models" / "candidates" / "sentiment"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "sentiment_grouped_evaluation.json"

SENTIMENT_QUERY = """
SELECT order_id, review_score, review_comment_message
FROM order_reviews
WHERE review_comment_message IS NOT NULL
  AND TRIM(review_comment_message) != ''
ORDER BY review_id;
"""


def map_sentiment_score(score):
    """Map valid 1-5 review scores using the existing label definitions."""
    numeric_score = pd.to_numeric(pd.Series([score]), errors="coerce").iloc[0]
    if pd.isna(numeric_score) or numeric_score not in {1, 2, 3, 4, 5}:
        return None
    if numeric_score >= 4:
        return "Positive"
    if numeric_score == 3:
        return "Neutral"
    return "Negative"


def _prepare_sentiment_data(
    frame: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series | None]:
    required = {"review_score", "review_comment_message"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Sentiment training data is missing columns: {missing}")

    text_values = frame["review_comment_message"].map(
        lambda value: value.strip() if isinstance(value, str) else ""
    )
    labels = frame["review_score"].map(map_sentiment_score)
    valid = text_values.ne("") & labels.notna()
    texts = text_values.loc[valid].reset_index(drop=True)
    targets = labels.loc[valid].reset_index(drop=True)
    groups = None
    if "order_id" in frame.columns:
        groups = frame.loc[valid, "order_id"].reset_index(drop=True)
        if groups.isna().any():
            raise ValueError(
                "Valid sentiment records contain missing order_id values; "
                "grouped evaluation cannot safely separate orders."
            )
        groups = groups.astype("string")
    if texts.empty:
        raise ValueError("No valid non-empty review text and 1-5 scores were found.")

    class_counts = targets.value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    insufficient = {
        label: int(count)
        for label, count in class_counts.items()
        if count < 2
    }
    if insufficient:
        raise ValueError(
            "Stratified sentiment evaluation needs at least two rows per class; "
            f"found insufficient counts: {insufficient}."
        )
    return texts, targets, groups


def prepare_sentiment_data(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return sanitized review texts and labels without exposing group identifiers."""
    texts, targets, _ = _prepare_sentiment_data(frame)
    return texts, targets


def _class_distribution(targets: pd.Series) -> dict[str, int]:
    counts = targets.value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
    return {label: int(counts.loc[label]) for label in SENTIMENT_LABELS}


def _sentiment_train_test_indices(
    targets: pd.Series,
    groups: pd.Series | None,
) -> tuple[np.ndarray, np.ndarray, dict, list[str]]:
    all_distribution = _class_distribution(targets)
    limitations = []
    if groups is None:
        try:
            train_indices, test_indices = train_test_split(
                np.arange(len(targets)),
                test_size=TEST_SIZE,
                random_state=RANDOM_SEED,
                stratify=targets,
            )
        except ValueError as exc:
            raise ValueError(
                "The review set is too small or imbalanced for a stratified "
                "review-level holdout."
            ) from exc
        limitations.append(
            "order_id is unavailable; this is a stratified review-level split and "
            "cannot prevent reviews from the same order crossing partitions."
        )
        split_strategy = "Stratified review-level 80/20 split; order_id unavailable."
        train_groups = test_groups = None
    else:
        if groups.isna().any():
            raise ValueError("order_id values must not be missing for grouped evaluation.")
        if groups.nunique() < 2:
            raise ValueError("Grouped evaluation requires at least two distinct orders.")

        splitter = GroupShuffleSplit(
            n_splits=256,
            test_size=TEST_SIZE,
            random_state=RANDOM_SEED,
        )
        all_indices = np.arange(len(targets))
        target_values = targets.to_numpy()
        group_values = groups.to_numpy()
        overall_proportions = targets.value_counts(normalize=True).reindex(
            SENTIMENT_LABELS, fill_value=0
        )
        best_any = None
        best_any_score = None
        best_complete = None
        best_complete_score = None

        for train_indices, test_indices in splitter.split(
            all_indices, target_values, group_values
        ):
            train_targets = targets.iloc[train_indices]
            test_targets = targets.iloc[test_indices]
            train_groups = set(groups.iloc[train_indices])
            test_groups = set(groups.iloc[test_indices])
            if not train_groups.isdisjoint(test_groups):
                raise RuntimeError("Order-grouped split unexpectedly overlaps groups.")

            test_proportions = test_targets.value_counts(normalize=True).reindex(
                SENTIMENT_LABELS, fill_value=0
            )
            class_error = sum(
                abs(float(test_proportions.loc[label] - overall_proportions.loc[label]))
                for label in SENTIMENT_LABELS
            )
            score = (
                abs(len(test_indices) / len(targets) - TEST_SIZE) + class_error,
                abs(len(test_groups) / groups.nunique() - TEST_SIZE),
            )
            if best_any_score is None or score < best_any_score:
                best_any = (train_indices, test_indices)
                best_any_score = score

            has_all_classes = (
                set(train_targets.unique()) == set(SENTIMENT_LABELS)
                and set(test_targets.unique()) == set(SENTIMENT_LABELS)
            )
            if has_all_classes and (
                best_complete_score is None or score < best_complete_score
            ):
                best_complete = (train_indices, test_indices)
                best_complete_score = score

        if best_any is None:
            raise ValueError("Could not construct an order-grouped sentiment split.")
        if best_complete is None:
            train_indices, test_indices = best_any
            train_distribution = _class_distribution(targets.iloc[train_indices])
            test_distribution = _class_distribution(targets.iloc[test_indices])
            missing_train = [
                label for label, count in train_distribution.items() if count == 0
            ]
            missing_test = [
                label for label, count in test_distribution.items() if count == 0
            ]
            limitations.append(
                "No sampled grouped split placed every sentiment class in both "
                "partitions; missing from train="
                f"{missing_train}, test={missing_test}. Review per-class support "
                "before interpreting aggregate metrics."
            )
            split_strategy = (
                "Fixed-seed order-grouped holdout; complete class coverage was not "
                "found in sampled splits."
            )
        else:
            train_indices, test_indices = best_complete
            split_strategy = (
                "Fixed-seed GroupShuffleSplit draws; selected to approximate "
                "80/20 row and class proportions while keeping order_id groups intact."
            )

        train_groups = set(groups.iloc[train_indices])
        test_groups = set(groups.iloc[test_indices])
        if not train_groups.isdisjoint(test_groups):
            raise RuntimeError("Order-grouped train and test partitions overlap.")

    train_targets = targets.iloc[train_indices]
    test_targets = targets.iloc[test_indices]
    summary = {
        "strategy": split_strategy,
        "random_seed": RANDOM_SEED,
        "test_size_target": TEST_SIZE,
        "order_grouped": groups is not None,
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "train_unique_orders": (
            int(len(train_groups)) if train_groups is not None else None
        ),
        "test_unique_orders": (
            int(len(test_groups)) if test_groups is not None else None
        ),
        "order_overlap_count": (
            int(len(train_groups.intersection(test_groups)))
            if train_groups is not None and test_groups is not None
            else None
        ),
        "class_distribution": {
            "all": all_distribution,
            "train": _class_distribution(train_targets),
            "test": _class_distribution(test_targets),
        },
    }
    return train_indices, test_indices, summary, limitations


def evaluate_sentiment_candidate(frame: pd.DataFrame) -> tuple[object, object, dict]:
    """Fit preprocessing on training reviews and evaluate an order-safe holdout."""
    texts, targets, groups = _prepare_sentiment_data(frame)
    train_indices, test_indices, split_summary, limitations = (
        _sentiment_train_test_indices(targets, groups)
    )
    x_train = texts.iloc[train_indices]
    x_test = texts.iloc[test_indices]
    y_train = targets.iloc[train_indices]
    y_test = targets.iloc[test_indices]

    vectorizer = TfidfVectorizer(max_features=5000)
    x_train_vectorized = vectorizer.fit_transform(x_train)
    x_test_vectorized = vectorizer.transform(x_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    model.fit(x_train_vectorized, y_train)
    predictions = model.predict(x_test_vectorized)

    report = classification_report(
        y_test,
        predictions,
        labels=list(SENTIMENT_LABELS),
        target_names=list(SENTIMENT_LABELS),
        output_dict=True,
        zero_division=0,
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=list(SENTIMENT_LABELS),
        average="macro",
        zero_division=0,
    )
    limitations.extend(
        [
            "Class probabilities are model scores and are not calibrated guarantees "
            "of sentiment correctness.",
            "The grouped holdout is not a temporal evaluation and may not represent "
            "future review distributions.",
        ]
    )
    evaluation = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_description": (
            "Non-empty order review comments with valid review scores from 1 to 5; "
            "review text is not included in this report."
        ),
        "split_strategy": split_summary["strategy"],
        "random_seed": split_summary["random_seed"],
        "class_labels": list(SENTIMENT_LABELS),
        "evaluation_configuration": {
            "test_size_target": split_summary["test_size_target"],
            "split_strategy": split_summary["strategy"],
            "order_grouped": split_summary["order_grouped"],
            "group_column": "order_id" if groups is not None else None,
            "random_seed": split_summary["random_seed"],
        },
        "class_distribution": {
            "all_valid_reviews": split_summary["class_distribution"]["all"],
            "train": split_summary["class_distribution"]["train"],
            "test": split_summary["class_distribution"]["test"],
        },
        "split": split_summary,
        "metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "per_class": {
                label: {
                    "precision": float(report[label]["precision"]),
                    "recall": float(report[label]["recall"]),
                    "f1": float(report[label]["f1-score"]),
                    "support": int(report[label]["support"]),
                }
                for label in SENTIMENT_LABELS
            },
            "classification_report": report,
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=list(SENTIMENT_LABELS)
            ).tolist(),
        },
        "model_configuration": {
            "vectorizer": "TfidfVectorizer",
            "max_features": 5000,
            "classifier": "LogisticRegression",
            "max_iter": 1000,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
        },
        "limitations": limitations,
    }
    return model, vectorizer, evaluation


def _new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{uuid4().hex[:8]}"


def train_sentiment_model(
    frame: pd.DataFrame | None = None,
    candidate_root: Path = DEFAULT_CANDIDATE_ROOT,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict:
    """Train an experimental candidate and persist its report separately."""
    if frame is None:
        engine = get_db_engine()
        with engine.connect() as connection:
            frame = pd.read_sql_query(text(SENTIMENT_QUERY), connection)

    model, vectorizer, evaluation = evaluate_sentiment_candidate(frame)
    run_id = _new_run_id()
    candidate_dir = Path(candidate_root) / run_id
    candidate_dir.mkdir(parents=True, exist_ok=False)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation["candidate_run_id"] = run_id

    joblib.dump(model, candidate_dir / "sentiment_model.pkl")
    joblib.dump(vectorizer, candidate_dir / "tfidf_vectorizer.pkl")
    manifest_path = candidate_dir / SENTIMENT_MANIFEST_NAME
    write_sentiment_manifest(
        manifest_path,
        model,
        vectorizer,
        candidate_dir / "sentiment_model.pkl",
        candidate_dir / "tfidf_vectorizer.pkl",
        training_context=evaluation["evaluation_configuration"],
    )
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(evaluation, stream, indent=2, allow_nan=False)

    print(f"[CANDIDATE] Sentiment artifacts: {candidate_dir}")
    print(f"[CANDIDATE] Artifact manifest: {manifest_path}")
    print(f"[CANDIDATE] Evaluation report: {report_path}")
    print("[CANDIDATE] Production sentiment artifacts were not modified or promoted.")
    return {
        "model": model,
        "vectorizer": vectorizer,
        "evaluation": evaluation,
        "candidate_dir": candidate_dir,
        "manifest_path": manifest_path,
        "report_path": report_path,
    }


if __name__ == "__main__":
    train_sentiment_model()
