"""FastAPI server for PoshanAI nutrition screening and community pattern queries."""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    COMMUNITY_PATTERNS_PATH,
    DISCLAIMER_TEXT,
    GUIDANCE_TEMPLATES,
    KNOWN_REGION_URBANICITY,
    LOW_CONFIDENCE_THRESHOLD,
    MODELS_PATH,
    WHO_CLASSES,
    WHO_LMS_PATH,
    WHO_TO_RISK_TIER,
)
from src.who_lms import compute_who_bmifa_zscore, load_who_lms


class AssessRequest(BaseModel):
    age: float = Field(..., description="Age in months or years")
    age_unit: Literal["YEARS", "MONTHS"]
    sex: Literal["FEMALE", "MALE"]
    region: str = Field(..., min_length=1)
    dietary_diversity: Literal["Low", "Medium", "High"]

    muac_cm: float | None = None
    wealth_quintile: int | None = Field(default=None, ge=1, le=5)
    household_size: int | None = Field(default=None, ge=1, le=50)
    food_security_tier: Literal["High", "Marginal", "Low", "VeryLow"] | None = None
    improved_water: bool | None = None
    improved_sanitation: bool | None = None
    activity_level: Literal["Low", "Moderate", "High"] | None = None


class AssessResponse(BaseModel):
    source: Literal["AI_MODEL"]
    model_track: Literal["standard", "muac_assisted"]
    predicted_bmi: float
    bmi_interval_80pct: list[float]
    metric_label: str
    who_zscore: float | None
    who_status: Literal["Underweight", "Normal", "Overweight", "Obese"]
    risk_tier: Literal["NORMAL", "AT_RISK", "NEEDS_ASSESSMENT"]
    confidence: float
    low_confidence_flag: bool
    class_probabilities: dict[str, float]
    reference_standard: str
    key_factors: list[str]
    guidance: str
    disclaimer: str


class AppState:
    models_bundle: dict[str, Any] | None = None
    who_lms: dict[str, dict[str, dict[str, float]]] | None = None
    community_patterns: dict[str, Any] | None = None


state = AppState()


def _load_artifacts() -> None:
    if state.models_bundle is None:
        state.models_bundle = joblib.load(MODELS_PATH)
    if state.who_lms is None:
        state.who_lms = load_who_lms(WHO_LMS_PATH)
    if state.community_patterns is None:
        with open(COMMUNITY_PATTERNS_PATH, "r", encoding="utf-8") as f:
            state.community_patterns = json.load(f)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_artifacts()
    yield


app = FastAPI(
    title="PoshanAI Screening API",
    version="1.0.0",
    description="Leak-free, guardrail-enforced community nutrition screening API.",
    lifespan=lifespan,
)


def _validate_physiological_bounds(req: AssessRequest) -> tuple[float, float]:
    """Enforce physiological OOD rejection (HTTP 422) and return (age_months, age_years)."""
    if not np.isfinite(req.age) or req.age < 0:
        raise HTTPException(status_code=422, detail="Age must be a non-negative finite number.")

    if req.age_unit == "MONTHS":
        if req.age > 60:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: age cannot exceed 60 when age_unit='MONTHS'. Use YEARS for older individuals.",
            )
        age_months = float(req.age)
        age_years = age_months / 12.0
    else:
        if req.age > 100:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: age cannot exceed 100 when age_unit='YEARS'.",
            )
        age_years = float(req.age)
        age_months = age_years * 12.0

    if req.muac_cm is not None:
        if not np.isfinite(req.muac_cm) or req.muac_cm <= 5.0 or req.muac_cm > 65.0:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: muac_cm must be within (5.0, 65.0] cm.",
            )
        if age_months < 60.0 and req.muac_cm > 26.0:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: MUAC > 26.0 cm is outside physiological bounds for under-5 children.",
            )
        if age_months >= 240.0 and req.muac_cm < 14.0:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: MUAC < 14.0 cm is outside physiological bounds for adults (20+ years).",
            )

    return age_months, age_years


def _infer_urban_rural(region: str) -> str | float:
    if region in KNOWN_REGION_URBANICITY:
        return KNOWN_REGION_URBANICITY[region]
    low = region.lower()
    if "rural" in low:
        return "Rural"
    if "urban" in low or "sector" in low or "city" in low:
        return "Urban"
    return np.nan


def _reference_standard_for_age(age_months: float) -> str:
    if age_months <= 60.0:
        return "WHO Child Growth Standards (0–60 months)"
    if age_months <= 228.0:
        return "WHO Growth Reference (5–19 years / 61–228 months)"
    return "WHO Adult BMI Cutoffs (kg/m²)"


def _build_key_factors(
    req: AssessRequest,
    age_months: float,
    muac_override: str | None,
) -> list[str]:
    factors: list[str] = []
    if muac_override == "SAM":
        factors.append(f"MUAC {req.muac_cm:.1f} cm is below the WHO SAM threshold (< 11.5 cm) for 6–59 months")
        factors.append("WHO MUAC screening rules override statistical BMI extrapolation when acute malnutrition thresholds are met")
    elif muac_override == "MAM":
        factors.append(f"MUAC {req.muac_cm:.1f} cm falls in the WHO MAM range (11.5–12.4 cm) for 6–59 months")
        factors.append("WHO MUAC screening rules override statistical BMI extrapolation when acute malnutrition thresholds are met")
    elif req.muac_cm is not None:
        factors.append(f"MUAC measurement ({req.muac_cm:.1f} cm) used by MUAC-assisted model")

    factors.append(f"{req.dietary_diversity} dietary diversity reported")

    if age_months <= 60.0:
        factors.append(f"Early-childhood screening window ({age_months:.0f} months)")
    elif age_months <= 228.0:
        factors.append(f"School-age / adolescent growth reference ({age_months / 12.0:.1f} years)")
    else:
        factors.append(f"Adult screening benchmark ({age_months / 12.0:.1f} years)")

    if req.food_security_tier in ("Low", "VeryLow"):
        factors.append(f"Household food security tier: {req.food_security_tier}")
    elif req.improved_water is False or req.improved_sanitation is False:
        factors.append("Unimproved household water or sanitation indicator reported")

    return factors[:4]


@app.get("/health")
def health() -> dict[str, Any]:
    _load_artifacts()
    assert state.models_bundle is not None and state.who_lms is not None
    return {
        "status": "ok",
        "service": "PoshanAI Screening API",
        "models_loaded": True,
        "tracks_available": list(state.models_bundle["tracks"].keys()),
        "who_lms_months_loaded": len(state.who_lms["MALE"]),
    }


@app.get("/community-patterns")
def community_patterns() -> dict[str, Any]:
    _load_artifacts()
    assert state.community_patterns is not None
    return state.community_patterns


@app.post("/assess", response_model=AssessResponse)
def assess(req: AssessRequest) -> AssessResponse:
    _load_artifacts()
    assert state.models_bundle is not None and state.who_lms is not None

    age_months, age_years = _validate_physiological_bounds(req)
    track_name: Literal["standard", "muac_assisted"] = (
        "muac_assisted" if req.muac_cm is not None else "standard"
    )
    track = state.models_bundle["tracks"][track_name]

    row: dict[str, Any] = {
        "sex": req.sex,
        "region": req.region,
        "urban_rural": _infer_urban_rural(req.region),
        "dietary_diversity": req.dietary_diversity,
        "food_security_tier": req.food_security_tier if req.food_security_tier is not None else np.nan,
        "activity_level": req.activity_level if req.activity_level is not None else np.nan,
        "age_months": age_months,
        "age_years": age_years,
        "wealth_quintile": float(req.wealth_quintile) if req.wealth_quintile is not None else np.nan,
        "household_size": float(req.household_size) if req.household_size is not None else np.nan,
        "improved_water": float(int(req.improved_water)) if req.improved_water is not None else np.nan,
        "improved_sanitation": float(int(req.improved_sanitation)) if req.improved_sanitation is not None else np.nan,
    }
    if track_name == "muac_assisted":
        assert req.muac_cm is not None
        row["muac_cm"] = float(req.muac_cm)
        row["muac_age_ratio"] = float(req.muac_cm) / (age_years + 1.0)

    input_df = pd.DataFrame([row])[track["features"]]
    for col in track["categorical_features"]:
        input_df[col] = input_df[col].astype(object)
    X = track["preprocessor"].transform(input_df)

    pred_bmi = float(track["bmi_point"].predict(X)[0])
    band = "<=60m" if age_months <= 60.0 else ("61-228m" if age_months <= 228.0 else ">228m")
    cqr_margin = float(
        track.get("cqr_margins_by_band", {}).get(band, track.get("cqr_margin_global", 0.0))
    )
    q10 = float(min(float(track["bmi_q10"].predict(X)[0]) - cqr_margin, pred_bmi))
    q90 = float(max(float(track["bmi_q90"].predict(X)[0]) + cqr_margin, pred_bmi))

    raw_probs = track["status_clf"].predict_proba(X)[0]
    classes = list(track["classes"])
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, raw_probs)}
    ordered_probs = {cls: prob_map.get(cls, 0.0) for cls in WHO_CLASSES}
    multipliers = track.get("class_multipliers", {})

    who_zscore = (
        round(z, 3)
        if (z := compute_who_bmifa_zscore(pred_bmi, age_months, req.sex, state.who_lms)) is not None
        else None
    )
    ref_std = _reference_standard_for_age(age_months)

    # Check deterministic WHO child MUAC safety override (6-59 months)
    muac_override: str | None = None
    if req.muac_cm is not None and 6.0 <= age_months < 60.0:
        if req.muac_cm < 11.5:
            muac_override = "SAM"
        elif req.muac_cm < 12.5:
            muac_override = "MAM"

    if muac_override is not None:
        who_status = "Underweight"
        risk_tier = "NEEDS_ASSESSMENT"
        confidence = 1.0
        low_confidence_flag = False
        ref_std = f"{ref_std} + WHO MUAC {muac_override} Threshold"
        guidance = GUIDANCE_TEMPLATES[f"{muac_override}_OVERRIDE"]
    else:
        adjusted_scores = {
            cls: ordered_probs[cls] * float(multipliers.get(cls, 1.0)) for cls in WHO_CLASSES
        }
        who_status = max(adjusted_scores, key=adjusted_scores.get)  # type: ignore[arg-type]
        confidence = round(float(ordered_probs[who_status]), 4)
        if confidence < LOW_CONFIDENCE_THRESHOLD:
            low_confidence_flag = True
            base_tier = WHO_TO_RISK_TIER[who_status]
            risk_tier = "AT_RISK" if base_tier == "NORMAL" else base_tier
            guidance = GUIDANCE_TEMPLATES["LOW_CONFIDENCE"]
        else:
            low_confidence_flag = False
            risk_tier = WHO_TO_RISK_TIER[who_status]
            guidance = GUIDANCE_TEMPLATES[who_status]

    return AssessResponse(
        source="AI_MODEL",
        model_track=track_name,
        predicted_bmi=round(pred_bmi, 2),
        bmi_interval_80pct=[round(q10, 2), round(q90, 2)],
        metric_label="Estimated BMI (kg/m²)",
        who_zscore=who_zscore,
        who_status=who_status,  # type: ignore[arg-type]
        risk_tier=risk_tier,  # type: ignore[arg-type]
        confidence=confidence,
        low_confidence_flag=low_confidence_flag,
        class_probabilities=ordered_probs,
        reference_standard=ref_std,
        key_factors=_build_key_factors(req, age_months, muac_override),
        guidance=guidance,
        disclaimer=DISCLAIMER_TEXT,
    )
