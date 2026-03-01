from typing import Dict, Optional, Tuple

import joblib
import pandas as pd
import requests

from src.data_collection import estimate_elevation_and_slope, fetch_nasa_daily


def auto_detect_location() -> Tuple[float, float, str]:
    response = requests.get("https://ipapi.co/json/", timeout=15)
    response.raise_for_status()
    data = response.json()
    return float(data["latitude"]), float(data["longitude"]), str(data.get("city", "Unknown"))


def geocode_location_name(city_or_village: str, district: str, state: str) -> Optional[Dict[str, float]]:
    query = ", ".join(
        part.strip() for part in [city_or_village, district, state, "India"] if part and part.strip()
    )
    if not query:
        return None

    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": query, "format": "json", "limit": 1, "countrycodes": "in"},
        headers={"User-Agent": "solar-safety-ml-app/1.0"},
        timeout=20,
    )
    response.raise_for_status()
    results = response.json()
    if not results:
        return None

    top = results[0]
    return {
        "latitude": float(top["lat"]),
        "longitude": float(top["lon"]),
        "display_name": str(top.get("display_name", query)),
    }


def build_feature_row(lat: float, lon: float, start: str, end: str) -> Dict[str, float]:
    weather = fetch_nasa_daily(lat=lat, lon=lon, start=start, end=end)
    topo = estimate_elevation_and_slope(lat=lat, lon=lon)
    return {
        "latitude": lat,
        "longitude": lon,
        **weather,
        **topo,
    }


def predict_safety(model_path: str, feature_dict: Dict[str, float]) -> Dict[str, float]:
    model = joblib.load(model_path)
    x = pd.DataFrame([feature_dict])
    pred = int(model.predict(x)[0])
    proba = model.predict_proba(x)
    classes = list(model.classes_)
    if 1 in classes:
        prob_safe = float(proba[0][classes.index(1)])
    else:
        prob_safe = 1.0 if pred == 1 else 0.0
    return {"safe_to_install": pred, "probability_safe": prob_safe}


def explain_safety(feature_dict: Dict[str, float]) -> Dict[str, list]:
    risks = []
    strengths = []

    irr = feature_dict["avg_solar_irradiance_kwh_m2_day"]
    temp = feature_dict["avg_temp_c"]
    wind = feature_dict["avg_wind_speed_m_s"]
    rain = feature_dict["annual_rainfall_mm"]
    elev = feature_dict["elevation_m"]
    slope = feature_dict["terrain_slope_percent"]

    if irr < 5.0:
        risks.append(f"Low solar irradiance ({irr:.2f} kWh/m2/day) can reduce generation output.")
    else:
        strengths.append(f"Good solar irradiance ({irr:.2f} kWh/m2/day).")

    if wind > 8.0:
        risks.append(f"Higher wind speed ({wind:.2f} m/s) may increase structural risk.")
    else:
        strengths.append(f"Wind speed ({wind:.2f} m/s) is within safer limits.")

    if rain > 1600:
        risks.append(f"High annual rainfall ({rain:.1f} mm) can increase maintenance and corrosion risk.")
    else:
        strengths.append(f"Rainfall ({rain:.1f} mm) is in manageable range.")

    if not (20 <= elev <= 1500):
        risks.append(f"Elevation ({elev:.1f} m) is outside preferred operating range.")
    else:
        strengths.append(f"Elevation ({elev:.1f} m) is suitable.")

    if slope > 6.0:
        risks.append(f"Steep terrain slope ({slope:.2f}%) can complicate mounting and safety.")
    else:
        strengths.append(f"Terrain slope ({slope:.2f}%) is installation-friendly.")

    if not (18 <= temp <= 36):
        risks.append(f"Average temperature ({temp:.2f} C) may reduce panel efficiency/lifespan.")
    else:
        strengths.append(f"Average temperature ({temp:.2f} C) is acceptable.")

    return {"risk_reasons": risks, "safe_factors": strengths}
