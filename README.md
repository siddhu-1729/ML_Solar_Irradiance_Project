# Solar Panel Installation Safety (Andhra Pradesh, India)

This project predicts whether a location is safe for solar panel installation using climate and terrain features.

## 1) What this project does
- Auto-collects data for Andhra Pradesh coordinates.
- Builds an ML dataset from:
  - NASA POWER climate variables.
  - Elevation API for topography and slope.
- Trains a classification model (`safe_to_install`: 0/1).
- Serves predictions in a Streamlit app.
- Supports automatic user location detection (IP-based).

## 2) Core features used
- `latitude`
- `longitude`
- `avg_solar_irradiance_kwh_m2_day`
- `avg_temp_c`
- `avg_wind_speed_m_s`
- `annual_rainfall_mm`
- `elevation_m`
- `terrain_slope_percent`

## 3) Dataset resources (India-friendly)
- NASA POWER Daily API (official): https://power.larc.nasa.gov/docs/services/api/temporal/daily/
- Open-Meteo Elevation API: https://open-meteo.com/en/docs/elevation-api
- Optional Kaggle solar/weather datasets (for extension): https://www.kaggle.com/search?q=india+solar+irradiance

## 4) Project structure
```text
ML Project/
  app.py
  requirements.txt
  README.md
  src/
    __init__.py
    data_collection.py
    train_model.py
    inference.py
  data/
    processed/
  models/
```

## 5) Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 6) Build Andhra dataset
This samples coordinate points within Andhra Pradesh bounds and fetches climate + terrain features.

```bash
python -m src.data_collection --n_points 250 --start 20230101 --end 20231231 --output data/processed/andhra_solar_dataset.csv
```

## 7) Train model and compute accuracy
```bash
python -m src.train_model --dataset data/processed/andhra_solar_dataset.csv --model_out models/solar_safety_model.joblib --metrics_out models/metrics.json
```

Model metrics saved:
- `models/metrics.json`: accuracy, precision, recall, F1, ROC-AUC, confusion matrix.

## 8) Run Streamlit app
```bash
streamlit run app.py
```

In app:
- Enable `Auto-detect my location (IP-based)` to fill lat/lon automatically.
- Click `Check Solar Installation Safety`.
- App fetches latest features for selected date range and predicts safety.

## 9) Training approach (how model is trained)
1. Generate coordinate samples in Andhra Pradesh.
2. For each point, fetch daily climate data from NASA POWER and aggregate to annual means/sums.
3. Fetch elevation and estimate slope from nearby elevation differences.
4. Create target label (`safe_to_install`) using engineering rules:
   - higher irradiance is better,
   - lower wind/rainfall risk is better,
   - moderate temperature is better,
   - low slope and practical elevation are better.
5. Split train/test (80/20, stratified).
6. Train `RandomForestClassifier` in a `Pipeline` with scaling.
7. Evaluate with accuracy, precision, recall, F1, ROC-AUC.

## 10) Important note on ground truth
Current labels are rule-generated, not field-survey labels.  
For production-level reliability, replace labels with real installation outcomes:
- historical project success/failure,
- maintenance incidents,
- structural audit outcomes,
- local utility/grid constraints.

## 11) Andhra Pradesh scope
Default coordinate sampling is constrained to Andhra Pradesh geographic bounds in `src/data_collection.py`.

## 12) Deployment (URL access)
This repo is now deployment-ready for Streamlit hosting.

Deployment files included:
- `.streamlit/config.toml`
- `runtime.txt`
- `packages.txt`
- `Procfile` (for Render-style platforms)

### Option A: Streamlit Community Cloud (recommended)
1. Push this project to GitHub.
2. Go to https://share.streamlit.io/
3. Create app:
   - Repository: your repo
   - Branch: `main` (or your branch)
   - Main file path: `app.py`
4. Deploy and wait for build.
5. You will get a public URL.

### Option B: Render
1. Push code to GitHub.
2. In Render, create `Web Service` from that repo.
3. Use:
   - Build command: `pip install -r requirements.txt`
   - Start command: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`
4. Deploy to get a URL.

### Notes for project submission
- Keep `models/solar_safety_model.joblib` and `models/metrics.json` in repo before deploy.
- If prediction fails at runtime, it is usually due to external API limits/network; retry or change date range.
