"""Manifest-validated, content-addressed loading for sentiment artifacts."""

import json
from pathlib import Path

import joblib
import streamlit as st

if __package__:
    from .sentiment_artifacts import (
        MANIFEST_VERSION,
        SENTIMENT_MANIFEST_NAME,
        artifact_identity,
        validate_sentiment_manifest,
    )
else:
    from sentiment_artifacts import (
        MANIFEST_VERSION,
        SENTIMENT_MANIFEST_NAME,
        artifact_identity,
        validate_sentiment_manifest,
    )


def artifact_version(path: Path) -> tuple[str, str]:
    return artifact_identity(Path(path))


@st.cache_resource
def _load_sentiment_artifacts(
    model_path: str,
    model_identity: tuple[str, str],
    vectorizer_path: str,
    vectorizer_identity: tuple[str, str],
    manifest_path: str,
    manifest_identity: tuple[str, str],
):
    model_file = Path(model_path)
    vectorizer_file = Path(vectorizer_path)
    manifest_file = Path(manifest_path)

    identities = (
        (model_file, model_identity, "model"),
        (vectorizer_file, vectorizer_identity, "vectorizer"),
        (manifest_file, manifest_identity, "manifest"),
    )
    for path, expected_identity, role in identities:
        current_identity = artifact_identity(path)
        if current_identity != expected_identity:
            raise ValueError(
                f"The sentiment {role} artifact changed while it was being loaded; "
                "retry loading the bundle."
            )

    try:
        with manifest_file.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid sentiment artifact manifest: {manifest_file}"
        ) from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid sentiment artifact manifest: {manifest_file}")
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported or invalid sentiment manifest version; "
            f"expected {MANIFEST_VERSION}."
        )
    artifact_entries = manifest.get("artifacts")
    if not isinstance(artifact_entries, dict):
        raise ValueError("Sentiment manifest is missing artifact identities.")
    for role, path, identity in (
        ("model", model_file, model_identity),
        ("vectorizer", vectorizer_file, vectorizer_identity),
    ):
        entry = artifact_entries.get(role)
        if not isinstance(entry, dict):
            raise ValueError(f"Sentiment manifest is missing the {role} identity.")
        if entry.get("filename") != path.name:
            raise ValueError(
                f"Sentiment manifest {role} filename does not match the loaded artifact."
            )
        if entry.get("sha256") != identity[1]:
            raise ValueError(
                f"Sentiment manifest {role} SHA-256 does not match the loaded artifact."
            )

    model = joblib.load(model_file)
    vectorizer = joblib.load(vectorizer_file)
    if not callable(getattr(model, "predict", None)):
        raise ValueError("The sentiment classifier does not provide predict().")
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("The sentiment classifier does not provide predict_proba().")
    if not callable(getattr(vectorizer, "transform", None)):
        raise ValueError("The sentiment vectorizer does not provide transform().")

    validate_sentiment_manifest(
        manifest,
        model_file,
        vectorizer_file,
        model,
        vectorizer,
    )
    for path, expected_identity, role in identities:
        if artifact_identity(path) != expected_identity:
            raise ValueError(
                f"The sentiment {role} artifact changed while it was being loaded; "
                "retry loading the bundle."
            )
    return model, vectorizer


def load_cached_sentiment_artifacts(
    model_path: Path,
    vectorizer_path: Path,
    manifest_path: Path | None = None,
):
    model_path = Path(model_path)
    vectorizer_path = Path(vectorizer_path)
    if manifest_path is None:
        manifest_path = model_path.parent / SENTIMENT_MANIFEST_NAME
    manifest_path = Path(manifest_path)

    model_identity = artifact_version(model_path)
    vectorizer_identity = artifact_version(vectorizer_path)
    manifest_identity = artifact_version(manifest_path)
    return _load_sentiment_artifacts(
        model_identity[0],
        model_identity,
        vectorizer_identity[0],
        vectorizer_identity,
        manifest_identity[0],
        manifest_identity,
    )
