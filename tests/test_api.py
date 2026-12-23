"""FastAPI TestClient & pipeline integrity tests for Project PoshanAI."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FORBIDDEN_LEAKAGE_COLUMNS, UNIFIED_DATASET_PATH, WHO_CLASSES
from src.main import app, state


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
    assert data["who_lms_months_loaded"] == 229
    assert set(data["tracks_available"]) == {"standard", "muac_assisted"}


def test_community_patterns_endpoint_sums_to_100(client: TestClient) -> None:
    resp = client.get("/community-patterns")
    assert resp.status_code == 200
    data = resp.json()
    assert data["k"] == 4
    assert len(data["clusters"]) == 4
    for flt in ("all", "rural", "urban", "under5"):
        assert sum(c["shares"][flt] for c in data["clusters"]) == 100


def test_assess_standard_track_child(client: TestClient) -> None:
    payload = {
        "age": 36,
        "age_unit": "MONTHS",
        "sex": "FEMALE",
        "region": "Sundarpur Block",
        "dietary_diversity": "Low",
        "wealth_quintile": 2,
        "household_size": 5,
        "improved_water": True,
        "improved_sanitation": False,
    }
    resp = client.post("/assess", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "AI_MODEL"
    assert data["model_track"] == "standard"
    assert data["bmi_interval_80pct"][0] <= data["predicted_bmi"] <= data["bmi_interval_80pct"][1]
    assert data["who_zscore"] is not None
    assert data["who_status"] in WHO_CLASSES
    assert data["risk_tier"] in {"NORMAL", "AT_RISK", "NEEDS_ASSESSMENT"}
    assert abs(sum(data["class_probabilities"].values()) - 1.0) < 0.02
    assert len(data["key_factors"]) >= 2
    assert data["disclaimer"]


def test_assess_muac_track_adult(client: TestClient) -> None:
    payload = {
        "age": 32,
        "age_unit": "YEARS",
        "sex": "MALE",
        "region": "Rampur Sector 2",
        "dietary_diversity": "High",
        "muac_cm": 31.0,
        "activity_level": "Moderate",
    }
    resp = client.post("/assess", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_track"] == "muac_assisted"
    assert data["who_zscore"] is None
    assert data["reference_standard"] == "WHO Adult BMI Cutoffs (kg/m²)"


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"age": 61, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Low"},
        {"age": 101, "age_unit": "YEARS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"},
        {"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Kalyanpur Rural", "dietary_diversity": "Medium", "muac_cm": 27.0},
        {"age": 28, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High", "muac_cm": 13.5},
    ],
)
def test_assess_physiological_ood_returns_422(client: TestClient, bad_payload: dict) -> None:
    resp = client.post("/assess", json=bad_payload)
    assert resp.status_code == 422


def test_assess_who_muac_sam_and_mam_overrides(client: TestClient) -> None:
    base = {
        "age": 24,
        "age_unit": "MONTHS",
        "sex": "FEMALE",
        "region": "Kalyanpur Rural",
        "dietary_diversity": "High",
    }
    sam_resp = client.post("/assess", json={**base, "muac_cm": 11.0})
    assert sam_resp.status_code == 200
    sam = sam_resp.json()
    assert sam["who_status"] == "Underweight"
    assert sam["risk_tier"] == "NEEDS_ASSESSMENT"
    assert sam["low_confidence_flag"] is False
    assert "SAM" in sam["reference_standard"]
    assert "11.5" in sam["guidance"]

    mam_resp = client.post("/assess", json={**base, "muac_cm": 12.0})
    assert mam_resp.status_code == 200
    mam = mam_resp.json()
    assert mam["who_status"] == "Underweight"
    assert mam["risk_tier"] == "NEEDS_ASSESSMENT"
    assert mam["low_confidence_flag"] is False
    assert "MAM" in mam["reference_standard"]
    assert "11.5" in mam["guidance"]


def test_assess_low_confidence_guardrail(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    track = state.models_bundle["tracks"]["standard"]
    orig_clf = track["status_clf"]

    class _LowConfClf:
        classes_ = orig_clf.classes_

        def predict_proba(self, X):
            # Force max prob < 0.55 while preserving class alignment
            return np.tile(np.array([0.42, 0.28, 0.20, 0.10]), (len(X), 1))

    monkeypatch.setitem(track, "status_clf", _LowConfClf())
    resp = client.post(
        "/assess",
        json={
            "age": 8,
            "age_unit": "YEARS",
            "sex": "MALE",
            "region": "Nandigram East",
            "dietary_diversity": "Medium",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["low_confidence_flag"] is True
    assert "direct" in data["guidance"].lower()


def test_unified_dataset_has_zero_leakage() -> None:
    df = pd.read_csv(UNIFIED_DATASET_PATH, nrows=50)
    cols_lower = {c.lower() for c in df.columns}
    assert not FORBIDDEN_LEAKAGE_COLUMNS.intersection(cols_lower)


def test_paq_l_sentinel_codes_not_mapped_to_high() -> None:
    from src.prepare_data import _nhanes_activity_level

    paq_df = pd.DataFrame(
        {
            "PAD800": [7777.0, 9999.0, 45.0],
            "PAD820": [9999.0, 7777.0, 30.0],
            "PAD680": [120.0, 9999.0, 120.0],
        }
    )
    levels = _nhanes_activity_level(paq_df)
    assert levels.iloc[0] == "Low"
    assert pd.isna(levels.iloc[1])
    assert levels.iloc[2] == "High"


def test_community_patterns_includes_finite_silhouette_score(client: TestClient) -> None:
    resp = client.get("/community-patterns")
    assert resp.status_code == 200
    data = resp.json()
    assert "silhouette_score" in data
    sil = data["silhouette_score"]
    assert isinstance(sil, float)
    assert np.isfinite(sil) and -1.0 <= sil <= 1.0


def test_cqr_widened_intervals_for_both_tracks(client: TestClient) -> None:
    for track_name in ("standard", "muac_assisted"):
        track = state.models_bundle["tracks"][track_name]
        assert "cqr_margin_global" in track
        assert set(track["cqr_margins_by_band"].keys()) == {"<=60m", "61-228m", ">228m"}

    t1 = client.post(
        "/assess",
        json={
            "age": 12,
            "age_unit": "YEARS",
            "sex": "FEMALE",
            "region": "Sundarpur Block",
            "dietary_diversity": "Medium",
        },
    ).json()
    assert t1["bmi_interval_80pct"][0] <= t1["predicted_bmi"] <= t1["bmi_interval_80pct"][1]

    t2 = client.post(
        "/assess",
        json={
            "age": 40,
            "age_unit": "YEARS",
            "sex": "MALE",
            "region": "Rampur Sector 2",
            "dietary_diversity": "High",
            "muac_cm": 32.0,
        },
    ).json()
    assert t2["bmi_interval_80pct"][0] <= t2["predicted_bmi"] <= t2["bmi_interval_80pct"][1]


def test_community_patterns_unique_titles_and_adult_zscore_null(client: TestClient) -> None:
    data = client.get("/community-patterns").json()
    titles = [c["title"] for c in data["clusters"]]
    assert len(titles) == len(set(titles)) == 4
    for c in data["clusters"]:
        if c["shares"]["under5"] == 0 and c["centroid_summary"]["mean_age_years"] > 45:
            assert c["centroid_summary"]["mean_who_zscore"] is None
        diet_pct = c["dietary_diversity_pct"]
        assert set(diet_pct.keys()) == {"Low", "Medium", "High"}
        assert sum(diet_pct.values()) == 100
        assert 0.0 <= c["bmi_risk_pct"] <= 100.0
        assert c["action_category"] in {"Further Assessment", "Nutrition Education", "Maintain Outreach"}


def test_sam_mam_confidence_is_one_and_boundary_non_override(client: TestClient) -> None:
    base = {
        "age": 24,
        "age_unit": "MONTHS",
        "sex": "FEMALE",
        "region": "Kalyanpur Rural",
        "dietary_diversity": "High",
    }
    for muac, tag in [(11.49, "SAM"), (11.5, "MAM"), (12.49, "MAM")]:
        res = client.post("/assess", json={**base, "muac_cm": muac})
        assert res.status_code == 200
        body = res.json()
        assert body["confidence"] == 1.0
        assert body["low_confidence_flag"] is False
        assert body["who_status"] == "Underweight"
        assert body["risk_tier"] == "NEEDS_ASSESSMENT"
        assert tag in body["reference_standard"]
        assert any("override" in f.lower() for f in body["key_factors"])

    # 12.5 cm is at/above MAM cutoff; 5 months is below 6-59m MUAC window
    non_override = client.post("/assess", json={**base, "muac_cm": 12.5}).json()
    assert "SAM" not in non_override["reference_standard"]
    assert "MAM" not in non_override["reference_standard"]

    infant = client.post("/assess", json={**base, "age": 5, "muac_cm": 11.0}).json()
    assert "SAM" not in infant["reference_standard"]


def test_track1_multipliers_capped_and_boundary_ages(client: TestClient) -> None:
    t1_mults = state.models_bundle["tracks"]["standard"]["class_multipliers"]
    assert all(1.0 <= v <= 4.0 for v in t1_mults.values())

    # Exact valid boundary endpoints (0m, 60m, 19y -> LMS; 20y -> Adult; MUAC 26.0 under-5, 14.0 adult)
    assert client.post("/assess", json={"age": 0, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}).status_code == 200
    assert client.post("/assess", json={"age": 60, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}).status_code == 200
    assert client.post("/assess", json={"age": 19, "age_unit": "YEARS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}).json()["who_zscore"] is not None
    assert client.post("/assess", json={"age": 20, "age_unit": "YEARS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}).json()["who_zscore"] is None
    assert client.post("/assess", json={"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "muac_cm": 26.0}).status_code == 200
    assert client.post("/assess", json={"age": 25, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High", "muac_cm": 14.0}).status_code == 200
    assert client.post("/assess", json={"age": 25, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High", "muac_cm": 13.9}).status_code == 422


def test_assess_direct_who_infant_with_extra_zscores_and_adult(client: TestClient) -> None:
    infant_res = client.post(
        "/assess",
        json={
            "age": 12,
            "age_unit": "MONTHS",
            "sex": "MALE",
            "region": "Sundarpur Block",
            "dietary_diversity": "Medium",
            "weight_kg": 9.65,
            "height_cm": 75.7,
            "head_circumference_cm": 46.1,
        },
    )
    assert infant_res.status_code == 200
    infant = infant_res.json()
    assert infant["source"] == "WHO_DIRECT"
    assert infant["model_track"] == "direct_who"
    expected_bmi = round(9.65 / ((75.7 / 100.0) ** 2), 2)
    assert infant["predicted_bmi"] == expected_bmi
    assert infant["bmi_interval_80pct"] == [expected_bmi, expected_bmi]
    assert infant["confidence"] == 1.0
    assert infant["low_confidence_flag"] is False
    assert infant["who_status"] == "Normal"
    assert infant["who_zscore"] is not None
    assert "Exact direct measurement" in infant["key_factors"]
    ez = infant["extra_zscores"]
    assert ez is not None
    assert set(ez.keys()) == {"waz", "laz", "wlz", "hcz"}
    assert all(abs(ez[k]) < 0.25 for k in ("waz", "laz", "wlz", "hcz"))

    adult_res = client.post(
        "/assess",
        json={
            "age": 35,
            "age_unit": "YEARS",
            "sex": "FEMALE",
            "region": "Rampur Sector 2",
            "dietary_diversity": "High",
            "weight_kg": 72.0,
            "height_cm": 160.0,
        },
    )
    assert adult_res.status_code == 200
    adult = adult_res.json()
    assert adult["model_track"] == "direct_who"
    assert adult["predicted_bmi"] == 28.12
    assert adult["who_zscore"] is None
    assert adult["extra_zscores"] is None
    assert adult["who_status"] == "Overweight"
    assert adult["risk_tier"] == "AT_RISK"


def test_assess_direct_who_with_muac_sam_override(client: TestClient) -> None:
    res = client.post(
        "/assess",
        json={
            "age": 24,
            "age_unit": "MONTHS",
            "sex": "FEMALE",
            "region": "Kalyanpur Rural",
            "dietary_diversity": "High",
            "weight_kg": 12.0,
            "height_cm": 86.0,
            "muac_cm": 11.2,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "WHO_DIRECT"
    assert body["model_track"] == "direct_who"
    assert body["who_status"] == "Underweight"
    assert body["risk_tier"] == "NEEDS_ASSESSMENT"
    assert body["confidence"] == 1.0
    assert "SAM" in body["reference_standard"]
    assert body["extra_zscores"] is not None
    assert body["extra_zscores"]["hcz"] is None


def test_assess_single_weight_only_routes_to_ml_without_leakage(client: TestClient) -> None:
    res = client.post(
        "/assess",
        json={
            "age": 36,
            "age_unit": "MONTHS",
            "sex": "FEMALE",
            "region": "Sundarpur Block",
            "dietary_diversity": "Low",
            "weight_kg": 14.0,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "AI_MODEL"
    assert body["model_track"] == "standard"
    assert body["extra_zscores"] is None


@pytest.mark.parametrize(
    "bad_anthro",
    [
        {"age": 12, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 0.4, "height_cm": 75.0},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 301.0, "height_cm": 175.0},
        {"age": 12, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 9.0, "height_cm": 29.0},
        {"age": 30, "age_unit": "YEARS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 65.0, "height_cm": 251.0},
        {"age": 12, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "head_circumference_cm": 19.0},
        {"age": 12, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "head_circumference_cm": 66.0},
        {"age": 25, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "head_circumference_cm": 48.0},
    ],
)
def test_assess_direct_anthropometry_ood_422(client: TestClient, bad_anthro: dict) -> None:
    res = client.post("/assess", json=bad_anthro)
    assert res.status_code == 422


def test_track1_never_escalates_to_needs_assessment(client: TestClient) -> None:
    # Cases where Track 1 predicts Obese with low confidence must cap at AT_RISK
    for payload in [
        {"age": 55, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Low", "activity_level": "Low"},
        {"age": 65, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Medium", "activity_level": "Low"},
        {"age": 22, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "High"},
    ]:
        res = client.post("/assess", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert body["model_track"] == "standard"
        assert body["risk_tier"] != "NEEDS_ASSESSMENT"
        if body["low_confidence_flag"] or body["who_status"] in ("Underweight", "Obese"):
            assert body["risk_tier"] == "AT_RISK"
            assert "estimate only" in body["guidance"].lower()


def test_low_confidence_track2_never_returns_needs_assessment(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    track = state.models_bundle["tracks"]["muac_assisted"]
    orig_clf = track["status_clf"]

    class _LowConfObeseClf:
        classes_ = orig_clf.classes_

        def predict_proba(self, X):
            # Force Obese top class but < 0.55 confidence
            probs = {"Normal": 0.34, "Obese": 0.48, "Overweight": 0.16, "Underweight": 0.02}
            return np.tile(np.array([probs[c] for c in orig_clf.classes_]), (len(X), 1))

    monkeypatch.setitem(track, "status_clf", _LowConfObeseClf())
    res = client.post(
        "/assess",
        json={
            "age": 30,
            "age_unit": "YEARS",
            "sex": "FEMALE",
            "region": "Urban",
            "dietary_diversity": "High",
            "muac_cm": 33.0,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model_track"] == "muac_assisted"
    assert body["low_confidence_flag"] is True
    assert body["risk_tier"] == "AT_RISK"


def test_high_confidence_track2_obese_returns_needs_assessment(client: TestClient) -> None:
    res = client.post(
        "/assess",
        json={
            "age": 30,
            "age_unit": "YEARS",
            "sex": "FEMALE",
            "region": "Urban",
            "dietary_diversity": "High",
            "muac_cm": 38.0,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model_track"] == "muac_assisted"
    assert body["who_status"] == "Obese"
    assert body["low_confidence_flag"] is False
    assert body["confidence"] >= 0.55
    assert body["risk_tier"] == "NEEDS_ASSESSMENT"


def test_api_key_verification_when_configured(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.main as main_mod

    secret = "test-poshan-secret"
    monkeypatch.setattr(main_mod, "EXPECTED_KEY_HASH", hashlib.sha256(secret.encode("utf-8")).hexdigest())

    assert client.get("/health").status_code == 200
    assert client.get("/community-patterns").status_code == 401
    assert client.get("/community-patterns", headers={"X-API-Key": "wrong"}).status_code == 403
    assert client.get("/community-patterns", headers={"X-API-Key": secret}).status_code == 200

    payload = {
        "age": 36,
        "age_unit": "MONTHS",
        "sex": "FEMALE",
        "region": "Sundarpur Block",
        "dietary_diversity": "Low",
    }
    assert client.post("/assess", json=payload).status_code == 401
    assert client.post("/assess", json=payload, headers={"X-API-Key": "wrong"}).status_code == 403
    assert client.post("/assess", json=payload, headers={"X-API-Key": secret}).status_code == 200
