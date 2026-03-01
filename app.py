import json
from datetime import date

import streamlit as st

from src.inference import (
    auto_detect_location,
    build_feature_row,
    explain_safety,
    geocode_location_name,
    predict_safety,
)


st.set_page_config(page_title="Solar Installation Safety - Andhra Pradesh", layout="wide")
st.title("Solar Panel Installation Safety Checker")
st.caption("Region focus: Andhra Pradesh, India")

MODEL_PATH = "models/solar_safety_model.joblib"
METRICS_PATH = "models/metrics.json"


def read_metrics() -> dict:
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


with st.sidebar:
    st.header("Location")
    location_mode = st.radio(
        "Location input mode",
        options=["Auto-detect (IP)", "Enter Coordinates", "Enter Village/City + District + State"],
        index=0,
    )

    lat_default, lon_default = 15.9129, 79.7400
    resolved_place = ""

    if location_mode == "Auto-detect (IP)":
        try:
            lat_detect, lon_detect, city = auto_detect_location()
            lat_default, lon_default = lat_detect, lon_detect
            resolved_place = city
            st.success(f"Detected city: {city}")
        except Exception as exc:
            st.warning(f"Auto-detection failed: {exc}")

    if location_mode == "Enter Village/City + District + State":
        village_or_city = st.text_input("Village/City", value="")
        district = st.text_input("District", value="")
        state = st.text_input("State", value="Andhra Pradesh")
        if st.button("Resolve to Coordinates"):
            try:
                geo = geocode_location_name(village_or_city, district, state)
                if geo is None:
                    st.error("Location not found. Please refine the names.")
                else:
                    lat_default = float(geo["latitude"])
                    lon_default = float(geo["longitude"])
                    resolved_place = str(geo["display_name"])
                    st.session_state["resolved_lat"] = lat_default
                    st.session_state["resolved_lon"] = lon_default
                    st.session_state["resolved_place"] = resolved_place
            except Exception as exc:
                st.error(f"Geocoding failed: {exc}")

        if "resolved_lat" in st.session_state and "resolved_lon" in st.session_state:
            lat_default = float(st.session_state["resolved_lat"])
            lon_default = float(st.session_state["resolved_lon"])
            resolved_place = str(st.session_state.get("resolved_place", "Resolved location"))
            st.info(f"Resolved: {resolved_place}")

    latitude = st.number_input("Latitude", value=float(lat_default), format="%.6f")
    longitude = st.number_input("Longitude", value=float(lon_default), format="%.6f")

    st.header("Data Window")
    start_date = st.date_input("Start date", value=date(2023, 1, 1))
    end_date = st.date_input("End date", value=date(2023, 12, 31))


col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Run Prediction")
    if st.button("Check Solar Installation Safety", type="primary"):
        with st.spinner("Fetching weather/topography data and predicting..."):
            features = build_feature_row(
                lat=float(latitude),
                lon=float(longitude),
                start=start_date.strftime("%Y%m%d"),
                end=end_date.strftime("%Y%m%d"),
            )
            prediction = predict_safety(MODEL_PATH, features)
            explanation = explain_safety(features)

        safe_label = "SAFE" if prediction["safe_to_install"] == 1 else "RISKY"
        if prediction["safe_to_install"] == 1:
            st.success(f"Result: {safe_label}")
        else:
            st.error(f"Result: {safe_label}")

        st.metric("Probability (safe)", f"{prediction['probability_safe'] * 100:.2f}%")
        if resolved_place:
            st.write(f"Resolved Location: {resolved_place}")

        if prediction["safe_to_install"] == 0:
            st.subheader("Why this location is risky")
            if explanation["risk_reasons"]:
                for reason in explanation["risk_reasons"]:
                    st.write(f"- {reason}")
            else:
                st.write("- The model predicts risk from combined feature interactions.")
        else:
            st.subheader("Why this location looks safe")
            if explanation["safe_factors"]:
                for item in explanation["safe_factors"]:
                    st.write(f"- {item}")

        st.write("Feature snapshot used by model:")
        st.dataframe(features)

with col2:
    st.subheader("Model Metrics")
    metrics = read_metrics()
    if metrics:
        st.write(f"Accuracy: {metrics.get('accuracy', 0):.4f}")
        st.write(f"F1 Score: {metrics.get('f1', 0):.4f}")
        st.write(f"ROC AUC: {metrics.get('roc_auc', 0):.4f}")
        st.write("Confusion Matrix:", metrics.get("confusion_matrix"))
    else:
        st.info("No trained model metrics found yet. Run training first.")
