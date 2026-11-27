# AGENTS.md

Guidance for automated agents contributing to this data science + data engineering repo.

## Project Summary
Rental price prediction for Michigan cities. The pipeline fetches listings (RentCast), clusters neighborhoods (K-Means on lat/lon), trains a CatBoost model on log(price), and serves predictions via a Flask API.

## Repo Map (key paths)
- `pipeline.py`: end-to-end workflow (backup → data fetch / `--from-local` → cleaning & unique-building clustering → feature engineering & GroupKFold CV → save model/metadata + precomputed comps metrics)
- `inference.py`: lightweight runtime module shared by serving and training (geocoding with cache/rate-limit, Haversine, engineered features, model loading, multiplicative intervals, vectorized comps lookup)
- `str_pipeline.py`: Short-Term Rental (STR) dynamic pricing & occupancy pipeline (pluggable external CSV ingestion or calibrated Michigan synthetic panel → CatBoost `MultiQuantile` ADR + monotonic Occupancy classifier → temporal holdout & RevPAN lift evaluation → save under `models/<city>/str/`)
- `str_inference.py`: lightweight STR runtime module (Michigan event calendar spatial-temporal features, Open-Meteo weather + climatology fallback, quantile ADR prediction, monotonic RevPAN optimizer, LTR vs. STR revenue projection)
- `config/events_mi.json`: Michigan local demand spike calendar (U-M/MSU home football, Commencement, Ann Arbor Art Fair, Move-In, Detroit & Traverse City events, US holiday weekends)
- `app.py`: Flask API + web UI (`/` LTR predictor, `/str` STR dynamic pricing & occupancy dashboard, `/api/predict`, `/api/str/predict`, `/api/str/events`)
- `rental_price_model.py`: data cleaning/imputation utilities + legacy model comparison script
- `train_pooled_sfh.py`: pooled Lansing + East Lansing Single Family model trainer (city-prefixed clusters)
- `evaluate_comps_knn.py`: vectorized leave-one-out comparable properties evaluator
- `city_config.py`: per-city config (`config/cities.json` loader, center coords, data/model paths)
- `data/<city>/raw/`: timestamped raw listings (immutable)
- `data/<city>/rentals_with_stats.csv`: processed dataset with clusters
- `models/<city>/`: current model + metadata
- `models/<city>/backups/`: previous models
- `models/pools/`: optional pooled multi-city models
- `templates/`, `static/`: web UI
- `tests/`: automated unit & API test suite (`python3 -m unittest discover -s tests`)
- `legacy/`, `scripts/viz/`: archived legacy scrapers/artifacts and cluster visualization scripts

## Environment & Secrets
- Create `.env.local` with `RENTCAST_API_KEY=...`.
- Never commit API keys or secrets.
- The pipeline loads `.env.local` via `python-dotenv`.

## Core Workflows
- Full pipeline:
  - `python3 pipeline.py --city ypsilanti`
  - `python3 pipeline.py --city ann_arbor`
- Retrain offline from latest raw snapshot: `python3 pipeline.py --from-local --city ypsilanti`
- Fetch only (no training): `python3 pipeline.py --dry-run --city ypsilanti`
- Append new listings: `python3 pipeline.py --append --city ypsilanti`
- Skip backup: `python3 pipeline.py --skip-backup --city ypsilanti`
- Pooled SFH model: `python3 train_pooled_sfh.py --verbose`
- STR dynamic pricing pipeline:
  - `python3 str_pipeline.py --city ann_arbor` (or `--all-trained`)
  - `python3 str_pipeline.py --city ann_arbor --from-csv path/to/str_calendar.csv` (swap in real AirDNA/Inside Airbnb/PMS data)
- API server: `python3 app.py` (default `http://localhost:5001`, STR UI at `/str`)
- Run tests: `python3 -m unittest discover -s tests -v`

## Data Engineering Best Practices
- Treat `data/<city>/raw/` as append-only; keep raw snapshots immutable.
- Prefer city-scoped data in `data/<city>/...` over legacy CSVs in repo root.
- Preserve schema consistency across runs (column names + dtypes).
- Validate incoming data: duplicates, missing lat/lon, price outliers.
- Keep reverse-geocoding polite (Nominatim rate limits); avoid tight loops.
- When adding new fields, update both training and inference paths.

## Modeling Best Practices
- Maintain feature parity between training and inference (`app.py`).
- Keep K-Means `random_state` fixed for stable clusters.
- Use CV RMSE as the primary metric; log it in metadata.
- Preserve log-price target transform for stability.
- Always back up the previous model before overwriting.

## Reproducibility
- Record training date, dataset size, and key metrics in metadata.
- Avoid ad-hoc edits to processed data; re-run the pipeline instead.
- When changing preprocessing, re-run CV and compare metrics.

## Adding a New City
1. Add city details to `city_config.py`.
2. Create `data/<city>/raw/` and `models/<city>/` folders.
3. Run `python3 pipeline.py --city <city_slug>`.
4. Confirm API can auto-detect the new city in `app.py`.

## Testing & Validation
- Automated test suite in `tests/`: run `python3 -m unittest discover -s tests -v` (or `pytest`).
- Minimum checks:
  - All tests pass.
  - Pipeline completes without errors.
  - Model + metadata saved under `models/<city>/`.
  - `POST /api/predict` returns a price, range, neighborhood, and comparable properties.

## Change Safety Checklist
- Does training/inference use the same features?
- Are new columns documented and handled in both paths?
- Did you preserve raw data snapshots?
- Did you update metadata and any relevant docs?
