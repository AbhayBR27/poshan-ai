"""FastAPI TestClient & pipeline integrity tests for Project PoshanAI."""

from __future__ import annotations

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
