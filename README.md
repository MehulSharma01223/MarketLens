# MarketLens

## Daily ETL

The daily workflow validates all required raw CSVs, runs the existing cleaning
pipeline into a temporary staging directory, validates the cleaned schemas and
rows, and uses the existing transactional PostgreSQL upsert. Cleaned CSVs are
published to `data/processed` only after the database transaction commits.
Repeated runs are safe because ingestion uses primary-key upserts and avoids
updates for unchanged rows.

The existing cleaner zero-pads postal prefixes, aggregates geolocation by
prefix, keeps the latest-answer row for duplicate review IDs, fills missing
product categories and dimensions, and excludes payment rows with non-positive
values. Run summaries include source and cleaned row counts; non-positive raw
payment counts are surfaced as data-quality warnings. These transformations do
not modify raw inputs.

The current cleaning manifest has nine required raw datasets; there are no
optional datasets. Database schema bootstrap is a separate, one-time setup task:
`python .\python\create_tables.py`. It only creates missing tables and indexes; it
does not migrate existing structures. Do not schedule schema bootstrap as part
of daily ETL.

The daily job does not run `feature_engineering.py`: that module builds the
delivery-model feature/target frame, which is not part of the relational table
schemas. It also never trains models, changes model metadata, or promotes
candidate artifacts.

### Run manually

From the nested MarketLens repository root, with the project environment
available and database settings supplied through the existing `.env` file:

```powershell
python .\python\daily_update.py
```

Use the dry run to validate and clean into temporary staging without connecting
to PostgreSQL or publishing files to `data/processed`:

```powershell
python .\python\daily_update.py --dry-run
```

Optional monitoring thresholds can be configured per invocation:

```powershell
python .\python\daily_update.py --max-row-change-ratio 0.50 --max-null-rate 0.25 --max-data-age-days 14
```

Threshold breaches are recorded as warnings; they do not silently discard rows.
Validation failures and ingestion errors return a non-zero exit code. A database
ingestion failure stops publication and later dependent steps. Ingestion uses
one transaction across all tables and batches; rerunning after correcting a
failure is safe.

### Windows Task Scheduler

Create a daily task manually; the project does not install or activate a
scheduled task. Set:

- **Program/script:** the project's Python executable, for example
  `C:\path\to\MarketLens\.venv\Scripts\python.exe`
- **Add arguments:** `python\daily_update.py`
- **Start in:** `C:\path\to\MarketLens`

Configure database environment variables or the existing `.env` file using the
same approach as manual execution. Do not put credentials in the task command.

### Logs and monitoring

- Rotating structured log: `reports/etl/daily_update.jsonl` (2 MB per file,
  five backups).
- Machine-readable run summaries: `reports/etl/etl_run_<run-id>.json`; the
  newest 30 summaries are retained.
- Each summary records step status, UTC start/end times, durations, safe error
  categories, dataset row counts, monitored null rates, source/database
  freshness, and SHA-256/timestamps for the five production model artifacts.
- Row-count changes above 50%, monitored null rates above 25%, and source data
  older than 14 days are warnings by default. Override with the command-line
  options above.
- The database freshness check is a read-only `MAX(order_purchase_timestamp)`
  query after ingestion. A missing or older database date is reported; freshness
  is never assumed.

Run summaries and logs contain no review text, database credentials, or
connection strings. Model artifact monitoring hashes existing production files
without loading or changing them.