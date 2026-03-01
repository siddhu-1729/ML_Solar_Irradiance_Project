import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import requests


NASA_BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"


@dataclass
class AndhraBounds:
    lat_min: float = 12.6
    lat_max: float = 19.2
    lon_min: float = 76.7
    lon_max: float = 84.9


def sample_points_in_andhra(n_points: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    b = AndhraBounds()
    latitudes = rng.uniform(b.lat_min, b.lat_max, n_points)
    longitudes = rng.uniform(b.lon_min, b.lon_max, n_points)
    return pd.DataFrame({"latitude": latitudes, "longitude": longitudes})


def fetch_nasa_daily(lat: float, lon: float, start: str, end: str) -> Dict[str, float]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start": start,
        "end": end,
        "community": "RE",
        "parameters": "ALLSKY_SFC_SW_DWN,T2M,WS2M,PRECTOTCORR",
        "format": "JSON",
    }
    response = requests.get(NASA_BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()["properties"]["parameter"]

    irr = pd.Series(data["ALLSKY_SFC_SW_DWN"], dtype="float64")
    temp = pd.Series(data["T2M"], dtype="float64")
    wind = pd.Series(data["WS2M"], dtype="float64")
    rain = pd.Series(data["PRECTOTCORR"], dtype="float64")

    return {
        "avg_solar_irradiance_kwh_m2_day": float(irr.mean()),
        "avg_temp_c": float(temp.mean()),
        "avg_wind_speed_m_s": float(wind.mean()),
        "annual_rainfall_mm": float(rain.sum()),
    }


def _get_elevation(lat: float, lon: float) -> float:
    params = {"latitude": lat, "longitude": lon}
    response = requests.get(ELEVATION_URL, params=params, timeout=20)
    response.raise_for_status()
    data = response.json()
    return float(data["elevation"][0])


def estimate_elevation_and_slope(lat: float, lon: float) -> Dict[str, float]:
    center = _get_elevation(lat, lon)

    delta = 0.02
    neighbors = [
        (lat + delta, lon),
        (lat - delta, lon),
        (lat, lon + delta),
        (lat, lon - delta),
    ]
    neighbor_elevs = [_get_elevation(la, lo) for la, lo in neighbors]

    max_diff = max(abs(center - e) for e in neighbor_elevs)
    distance_m = 0.02 * 111_000
    slope_percent = (max_diff / distance_m) * 100.0

    return {"elevation_m": center, "terrain_slope_percent": float(slope_percent)}


def label_safety(row: pd.Series) -> int:
    score = 0
    # Keep criteria intentionally strict so the dataset has both safe/risky classes.
    if row["avg_solar_irradiance_kwh_m2_day"] >= 5.0:
        score += 1
    if row["avg_wind_speed_m_s"] <= 8:
        score += 1
    if row["annual_rainfall_mm"] <= 1600:
        score += 1
    if 20 <= row["elevation_m"] <= 1500:
        score += 1
    if row["terrain_slope_percent"] <= 6:
        score += 1
    if 18 <= row["avg_temp_c"] <= 36:
        score += 1
    return 1 if score >= 5 else 0


def build_dataset(n_points: int, start: str, end: str, sleep_sec: float = 0.4) -> pd.DataFrame:
    points = sample_points_in_andhra(n_points=n_points)
    rows: List[Dict[str, float]] = []

    for i, row in points.iterrows():
        lat = float(row["latitude"])
        lon = float(row["longitude"])

        try:
            nasa_features = fetch_nasa_daily(lat, lon, start, end)
            topo_features = estimate_elevation_and_slope(lat, lon)

            features = {
                "latitude": lat,
                "longitude": lon,
                **nasa_features,
                **topo_features,
            }
            features["safe_to_install"] = label_safety(pd.Series(features))
            rows.append(features)
            print(f"[{i+1}/{len(points)}] collected")
        except Exception as exc:
            print(f"[{i+1}/{len(points)}] failed: {exc}")

        time.sleep(sleep_sec)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_points", type=int, default=250)
    parser.add_argument("--start", type=str, default="20230101")
    parser.add_argument("--end", type=str, default="20231231")
    parser.add_argument("--output", type=str, default="data/processed/andhra_solar_dataset.csv")
    args = parser.parse_args()

    df = build_dataset(n_points=args.n_points, start=args.start, end=args.end)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved dataset: {args.output} rows={len(df)}")


if __name__ == "__main__":
    main()
