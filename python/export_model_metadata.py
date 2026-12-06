"""Compatibility guard for the legacy production-metadata exporter."""


def export_metadata() -> None:
    raise RuntimeError(
        "This legacy exporter is disabled because it overwrites protected "
        "production metadata and evaluates with a row-wise split. Use "
        "python/train_delay_model.py to create a grouped-split candidate report "
        "under reports/delivery_delay_candidates/."
    )


if __name__ == "__main__":
    export_metadata()
