"""Manifest creation and validation for paired sentiment artifacts."""

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import scipy
import sklearn

MANIFEST_VERSION = 1
SENTIMENT_MANIFEST_NAME = "sentiment_manifest.json"
EXPECTED_SENTIMENT_CLASSES = ("Negative", "Neutral", "Positive")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_identity(path: Path) -> tuple[str, str]:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Required sentiment artifact is missing: {artifact_path}"
        )
    return str(artifact_path.resolve()), sha256_file(artifact_path)


def vocabulary_fingerprint(vectorizer: Any) -> str:
    vocabulary = getattr(vectorizer, "vocabulary_", None)
    if not isinstance(vocabulary, dict):
        raise ValueError("The sentiment vectorizer has no fitted vocabulary.")
    canonical_vocabulary = sorted(
        (str(token), int(index)) for token, index in vocabulary.items()
    )
    payload = json.dumps(
        canonical_vocabulary,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def runtime_package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "joblib": joblib.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return repr(value)


def build_sentiment_manifest(
    model: Any,
    vectorizer: Any,
    model_path: Path,
    vectorizer_path: Path,
    training_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model_path = Path(model_path)
    vectorizer_path = Path(vectorizer_path)
    model_features = getattr(model, "n_features_in_", None)
    vectorizer_features = len(getattr(vectorizer, "vocabulary_", {}))
    if model_features != vectorizer_features:
        raise ValueError(
            "Cannot create sentiment manifest: classifier and vectorizer "
            "feature dimensions differ."
        )

    classes = [str(value) for value in getattr(model, "classes_", [])]
    if set(classes) != set(EXPECTED_SENTIMENT_CLASSES):
        raise ValueError(
            "Cannot create sentiment manifest: classifier classes must be "
            "Negative, Neutral, and Positive."
        )

    training_configuration = {
        "classifier": _json_safe(model.get_params(deep=False)),
        "vectorizer": _json_safe(vectorizer.get_params(deep=False)),
        "context": _json_safe(training_context or {}),
    }
    return {
        "manifest_version": MANIFEST_VERSION,
        "artifacts": {
            "model": {
                "filename": model_path.name,
                "sha256": sha256_file(model_path),
            },
            "vectorizer": {
                "filename": vectorizer_path.name,
                "sha256": sha256_file(vectorizer_path),
            },
        },
        "vocabulary_sha256": vocabulary_fingerprint(vectorizer),
        "feature_dimensions": {
            "classifier_input": int(model_features),
            "vectorizer_output": int(vectorizer_features),
        },
        "class_labels": classes,
        "training_configuration": training_configuration,
        "package_versions": runtime_package_versions(),
        "package_versions_scope": (
            "Runtime observed when this manifest was generated; original training "
            "versions are only confirmed when separately recorded in context."
        ),
    }


def write_sentiment_manifest(
    manifest_path: Path,
    model: Any,
    vectorizer: Any,
    model_path: Path,
    vectorizer_path: Path,
    training_context: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_sentiment_manifest(
        model,
        vectorizer,
        model_path,
        vectorizer_path,
        training_context,
    )
    mode = "w" if overwrite else "x"
    with manifest_path.open(mode, encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def validate_sentiment_manifest(
    manifest: Any,
    model_path: Path,
    vectorizer_path: Path,
    model: Any,
    vectorizer: Any,
) -> None:
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported or invalid sentiment manifest version; "
            f"expected {MANIFEST_VERSION}."
        )

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Sentiment manifest is missing artifact identities.")
    for role, path in (("model", model_path), ("vectorizer", vectorizer_path)):
        entry = artifacts.get(role)
        if not isinstance(entry, dict):
            raise ValueError(f"Sentiment manifest is missing the {role} identity.")
        if entry.get("filename") != Path(path).name:
            raise ValueError(
                f"Sentiment manifest {role} filename does not match the loaded artifact."
            )
        if entry.get("sha256") != sha256_file(path):
            raise ValueError(
                f"Sentiment manifest {role} SHA-256 does not match the loaded artifact."
            )

    classes = [str(value) for value in getattr(model, "classes_", [])]
    if classes != manifest.get("class_labels"):
        raise ValueError(
            "Sentiment manifest class labels do not match the classifier."
        )
    if set(classes) != set(EXPECTED_SENTIMENT_CLASSES):
        raise ValueError(
            "The sentiment classifier must contain Negative, Neutral, and Positive."
        )

    vocabulary = getattr(vectorizer, "vocabulary_", None)
    model_features = getattr(model, "n_features_in_", None)
    if not isinstance(vocabulary, dict) or model_features is None:
        raise ValueError("Sentiment artifacts are missing fitted feature metadata.")
    dimensions = {
        "classifier_input": int(model_features),
        "vectorizer_output": len(vocabulary),
    }
    if dimensions != manifest.get("feature_dimensions"):
        raise ValueError("Sentiment manifest feature dimensions do not match artifacts.")
    if len(vocabulary) != model_features:
        raise ValueError(
            "The sentiment classifier and vectorizer have incompatible feature sizes."
        )
    if vocabulary_fingerprint(vectorizer) != manifest.get("vocabulary_sha256"):
        raise ValueError(
            "Sentiment manifest vocabulary fingerprint does not match the vectorizer."
        )

    versions = manifest.get("package_versions")
    current_versions = runtime_package_versions()
    if versions != current_versions:
        raise ValueError(
            "Sentiment artifact package versions do not match the current runtime; "
            "load the bundle in its recorded environment or create a validated bundle."
        )
