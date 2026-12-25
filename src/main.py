"""FastAPI server for PoshanAI nutrition screening and community pattern queries."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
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
from src.who_lms import (
    classify_who_status,
    compute_who_0_24m_extra_zscores,
    compute_who_bmifa_zscore,
    load_who_0_24m_tables,
    load_who_lms,
)


class AssessRequest(BaseModel):
    age: float = Field(..., description="Age in months or years")
    age_unit: Literal["YEARS", "MONTHS"]
    sex: Literal["FEMALE", "MALE"]
    region: str = Field(..., min_length=1)
    dietary_diversity: Literal["Low", "Medium", "High"]

    weight_kg: float | None = None
    height_cm: float | None = None
    head_circumference_cm: float | None = None
    muac_cm: float | None = None
    wealth_quintile: int | None = Field(default=None, ge=1, le=5)
    household_size: int | None = Field(default=None, ge=1, le=50)
    food_security_tier: Literal["High", "Marginal", "Low", "VeryLow"] | None = None
    improved_water: bool | None = None
    improved_sanitation: bool | None = None
    activity_level: Literal["Low", "Moderate", "High"] | None = None


AssessmentRequest = AssessRequest


class AssessResponse(BaseModel):
    source: Literal["AI_MODEL", "WHO_DIRECT"]
    model_track: Literal["standard", "muac_assisted", "direct_who"]
    predicted_bmi: float
    bmi_interval_80pct: list[float]
    metric_label: str
    who_zscore: float | None
    extra_zscores: dict[str, float | None] | None = None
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
    who_0_24m: dict[str, Any] | None = None
    community_patterns: dict[str, Any] | None = None


state = AppState()

EXPECTED_KEY_HASH = os.getenv("POSHAN_API_KEY_SHA256", "").strip().lower()


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    if not EXPECTED_KEY_HASH:
        return
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header.")
    provided_hash = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(provided_hash, EXPECTED_KEY_HASH):
        raise HTTPException(status_code=403, detail="Invalid API key.")


def _load_artifacts() -> None:
    if state.models_bundle is None:
        state.models_bundle = joblib.load(MODELS_PATH)
    if state.who_lms is None:
        state.who_lms = load_who_lms(WHO_LMS_PATH)
    if state.who_0_24m is None:
        state.who_0_24m = load_who_0_24m_tables()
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000.0
    print(f"REQ {request.method} {request.url.path} -> {response.status_code} ({ms:.0f}ms)", flush=True)
    return response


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

    if req.weight_kg is not None:
        if not np.isfinite(req.weight_kg) or req.weight_kg < 0.5 or req.weight_kg > 300.0:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: weight_kg must be within [0.5, 300.0] kg.",
            )

    if req.height_cm is not None:
        if not np.isfinite(req.height_cm) or req.height_cm < 30.0 or req.height_cm > 250.0:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: height_cm must be within [30.0, 250.0] cm.",
            )

    if req.head_circumference_cm is not None:
        if age_months > 24.0:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: head_circumference_cm is only applicable for ages 0–24 months.",
            )
        if not np.isfinite(req.head_circumference_cm) or req.head_circumference_cm < 20.0 or req.head_circumference_cm > 65.0:
            raise HTTPException(
                status_code=422,
                detail="Physiological OOD: head_circumference_cm must be within [20.0, 65.0] cm.",
            )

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
    direct_who: bool = False,
) -> list[str]:
    factors: list[str] = []
    if direct_who:
        factors.append("Exact direct measurement")
        if age_months < 24.0:
            factors.append("WHO 0–24m recumbent length basis (±0.7 cm if measured standing)")
    if muac_override == "SAM":
        factors.append(f"MUAC {req.muac_cm:.1f} cm is below the WHO SAM threshold (< 11.5 cm) for 6–59 months")
        factors.append("WHO MUAC screening rules override statistical BMI extrapolation when acute malnutrition thresholds are met")
    elif muac_override == "MAM":
        factors.append(f"MUAC {req.muac_cm:.1f} cm falls in the WHO MAM range (11.5–12.4 cm) for 6–59 months")
        factors.append("WHO MUAC screening rules override statistical BMI extrapolation when acute malnutrition thresholds are met")
    elif req.muac_cm is not None:
        factors.append(f"MUAC measurement ({req.muac_cm:.1f} cm) used by {'direct+MUAC' if direct_who else 'MUAC-assisted model'}")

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


@app.api_route("/", methods=["GET", "HEAD"])
@app.api_route("/health", methods=["GET", "HEAD"])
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

@app.get("/community-patterns", dependencies=[Depends(verify_api_key)])
def community_patterns() -> dict[str, Any]:
    _load_artifacts()
    assert state.community_patterns is not None
    return state.community_patterns


@app.post("/assess", response_model=AssessResponse, dependencies=[Depends(verify_api_key)])
def assess(req: AssessRequest) -> AssessResponse:
    _load_artifacts()
    assert state.models_bundle is not None and state.who_lms is not None

    age_months, age_years = _validate_physiological_bounds(req)

    # Check deterministic WHO child MUAC safety override (6-59 months)
    muac_override: str | None = None
    if req.muac_cm is not None and 6.0 <= age_months < 60.0:
        if req.muac_cm < 11.5:
            muac_override = "SAM"
        elif req.muac_cm < 12.5:
            muac_override = "MAM"

    # Mode 1: Direct WHO Anthropometric Screening (weight_kg AND height_cm both provided)
    if req.weight_kg is not None and req.height_cm is not None:
        bmi = float(req.weight_kg) / ((float(req.height_cm) / 100.0) ** 2)
        bmi_rounded = round(bmi, 2)
        who_status_direct, raw_z, ref_std = classify_who_status(bmi, age_months, req.sex, state.who_lms)
        who_zscore = round(raw_z, 3) if raw_z is not None else None
        extra_zscores = compute_who_0_24m_extra_zscores(
            sex=req.sex,
            age_months=age_months,
            weight_kg=req.weight_kg,
            height_cm=req.height_cm,
            head_circumference_cm=req.head_circumference_cm,
            extra_tables=state.who_0_24m,
        )

        if muac_override is not None:
            who_status = "Underweight"
            risk_tier = "NEEDS_ASSESSMENT"
            ref_std = f"{ref_std} + WHO MUAC {muac_override} Threshold"
            guidance = GUIDANCE_TEMPLATES[f"{muac_override}_OVERRIDE"]
        else:
            who_status = who_status_direct
            if who_status in ("Underweight", "Obese") or (
                who_zscore is not None and (who_zscore < -2.0 or who_zscore > 2.0)
            ):
                risk_tier = "NEEDS_ASSESSMENT"
            else:
                risk_tier = WHO_TO_RISK_TIER[who_status]
            guidance = GUIDANCE_TEMPLATES[who_status]

        ordered_probs = {cls: (1.0 if cls == who_status else 0.0) for cls in WHO_CLASSES}
        return AssessResponse(
            source="WHO_DIRECT",
            model_track="direct_who",
            predicted_bmi=bmi_rounded,
            bmi_interval_80pct=[bmi_rounded, bmi_rounded],
            metric_label="Measured BMI (kg/m²)",
            who_zscore=who_zscore,
            extra_zscores=extra_zscores,
            who_status=who_status,  # type: ignore[arg-type]
            risk_tier=risk_tier,  # type: ignore[arg-type]
            confidence=1.0,
            low_confidence_flag=False,
            class_probabilities=ordered_probs,
            reference_standard=ref_std,
            key_factors=_build_key_factors(req, age_months, muac_override, direct_who=True),
            guidance=guidance,
            disclaimer=DISCLAIMER_TEXT,
        )

    # Modes 2 & 3: Leak-free ML Tracks (never receive weight_kg, height_cm, or head_circumference_cm)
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
        "diet_quality_rating": np.nan,
        "recent_illness": np.nan,
        "age_months": age_months,
        "age_years": age_years,
        "wealth_quintile": float(req.wealth_quintile) if req.wealth_quintile is not None else np.nan,
        "household_size": float(req.household_size) if req.household_size is not None else np.nan,
        "improved_water": float(int(req.improved_water)) if req.improved_water is not None else np.nan,
        "improved_sanitation": float(int(req.improved_sanitation)) if req.improved_sanitation is not None else np.nan,
        "food_groups_count": np.nan,
        "ever_breastfed": np.nan,
        "meals_out_per_week": np.nan,
        "illness_fever": np.nan,
        "illness_cough": np.nan,
        "illness_diarrhea": np.nan,
    }
    if track_name == "muac_assisted":
        assert req.muac_cm is not None
        row["muac_cm"] = float(req.muac_cm)
        row["muac_age_ratio"] = float(req.muac_cm) / (age_years + 1.0)

    input_df = pd.DataFrame([row])[track["features"]]
    for col in track["categorical_features"]:
        input_df[col] = input_df[col].astype(object)
    X = track["preprocessor"].transform(input_df)

    band = "<=60m" if age_months <= 60.0 else ("61-228m" if age_months <= 228.0 else ">228m")
    band_bundle = track["bands"][band] if "bands" in track else track

    pred_bmi = float(band_bundle["bmi_point"].predict(X)[0])
    cqr_margin = float(
        band_bundle.get("cqr_margin", track.get("cqr_margins_by_band", {}).get(band, track.get("cqr_margin_global", 0.0)))
    )
    q10 = float(min(float(band_bundle["bmi_q10"].predict(X)[0]) - cqr_margin, pred_bmi))
    q90 = float(max(float(band_bundle["bmi_q90"].predict(X)[0]) + cqr_margin, pred_bmi))

    # Support test monkeypatching via track["status_clf"] while routing by band in normal inference
    default_track_clf = track["bands"][">228m"]["status_clf"] if "bands" in track else track["status_clf"]
    if "bands" in track and track.get("status_clf") is not default_track_clf:
        status_clf = track["status_clf"]
        classes = list(getattr(status_clf, "classes_", band_bundle["classes"]))
    else:
        status_clf = band_bundle["status_clf"]
        classes = list(band_bundle["classes"])

    raw_probs = status_clf.predict_proba(X)[0]
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, raw_probs)}
    ordered_probs = {cls: prob_map.get(cls, 0.0) for cls in WHO_CLASSES}
    multipliers = band_bundle.get("class_multipliers", track.get("class_multipliers", {}))

    who_zscore = (
        round(z, 3)
        if (z := compute_who_bmifa_zscore(pred_bmi, age_months, req.sex, state.who_lms)) is not None
        else None
    )
    ref_std = _reference_standard_for_age(age_months)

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
        low_confidence_flag = confidence < LOW_CONFIDENCE_THRESHOLD

        if track_name == "standard":
            # Never escalate unmeasured Track 1 estimates to NEEDS_ASSESSMENT
            if low_confidence_flag or who_status in ("Underweight", "Obese"):
                risk_tier = "AT_RISK"
                guidance = GUIDANCE_TEMPLATES["ESTIMATE_ONLY"]
            else:
                risk_tier = WHO_TO_RISK_TIER[who_status]
                guidance = GUIDANCE_TEMPLATES[who_status]
        else:
            # Track 2 (muac_assisted): NEEDS_ASSESSMENT only if high confidence and Underweight/Obese
            if low_confidence_flag:
                risk_tier = "AT_RISK"
                guidance = GUIDANCE_TEMPLATES["LOW_CONFIDENCE"]
            else:
                risk_tier = WHO_TO_RISK_TIER[who_status]
                guidance = GUIDANCE_TEMPLATES[who_status]

    return AssessResponse(
        source="AI_MODEL",
        model_track=track_name,
        predicted_bmi=round(pred_bmi, 2),
        bmi_interval_80pct=[round(q10, 2), round(q90, 2)],
        metric_label="Estimated BMI (kg/m²)",
        who_zscore=who_zscore,
        extra_zscores=None,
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
