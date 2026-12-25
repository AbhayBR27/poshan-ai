"""Export trained Phase 2 LightGBM boosters, metadata, and 100 holdout parity vectors for pure-Rust inference."""

from __future__ import annotations

import gzip
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARTIFACTS_DIR,
    DISCLAIMER_TEXT,
    EXTENDED_CATEGORICAL_FEATURES,
    EXTENDED_MUAC_FEATURES,
    EXTENDED_STANDARD_FEATURES,
    GUIDANCE_TEMPLATES,
    KNOWN_REGION_URBANICITY,
    LOW_CONFIDENCE_THRESHOLD,
    MODELS_PATH,
    RANDOM_STATE,
    SPLIT_HOLDOUT_DHS_CLUSTER,
    SPLIT_HOLDOUT_IHDS_CLUSTER,
    SPLIT_HOLDOUT_NHANES_21_23,
    UNIFIED_DATASET_PATH,
    WHO_CLASSES,
    WHO_TO_RISK_TIER,
)
from src.who_lms import (
    classify_who_status,
    compute_who_bmifa_zscore,
    load_who_lms,
)

RUST_BUNDLE_DIR = ARTIFACTS_DIR / "rust_bundle"
RUST_MODELS_DIR = RUST_BUNDLE_DIR / "models"
RUST_METADATA_PATH = RUST_BUNDLE_DIR / "metadata.json"
RUST_PARITY_PATH = RUST_BUNDLE_DIR / "parity_vectors.json"

BAND_SLUGS = {
    "<=60m": "under5",
    "61-228m": "youth",
    ">228m": "adult",
}


def _clean_json_value(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)


def _strip_tree_node(node: dict[str, Any]) -> dict[str, Any]:
    """Keep only inference-required fields from a LightGBM tree node."""
    if "leaf_value" in node:
        return {"leaf_value": node["leaf_value"]}
    return {
        "split_feature": node["split_feature"],
        "threshold": node["threshold"],
        "decision_type": node["decision_type"],
        "default_left": node["default_left"],
        "missing_type": node["missing_type"],
        "left_child": _strip_tree_node(node["left_child"]),
        "right_child": _strip_tree_node(node["right_child"]),
    }


def _dump_booster_json_gz(estimator: Any, out_path: Path) -> None:
    raw_dump = estimator.booster_.dump_model()
    compact_dump = {
        "name": raw_dump.get("name", "tree"),
        "num_class": raw_dump["num_class"],
        "num_tree_per_iteration": raw_dump["num_tree_per_iteration"],
        "average_output": raw_dump.get("average_output", False),
        "objective": raw_dump.get("objective"),
        "tree_info": [
            {
                "tree_index": t["tree_index"],
                "shrinkage": t["shrinkage"],
                "tree_structure": _strip_tree_node(t["tree_structure"]),
            }
            for t in raw_dump["tree_info"]
        ],
    }
    payload = json.dumps(compact_dump, separators=(",", ":")).encode("utf-8")
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write(payload)


def _extract_isotonic_curves(cal_clf: Any, classes: list[str]) -> dict[str, dict[str, list[float]]]:
    cc = cal_clf.calibrated_classifiers_[0]
    curves: dict[str, dict[str, list[float]]] = {}
    if len(cc.calibrators) == 1 and len(classes) == 2:
        iso = cc.calibrators[0]
        curves["positive"] = {
            "x_thresholds": [round(float(x), 10) for x in iso.X_thresholds_],
            "y_thresholds": [round(float(y), 10) for y in iso.y_thresholds_],
        }
    else:
        for cls_name, iso in zip(classes, cc.calibrators):
            curves[str(cls_name)] = {
                "x_thresholds": [round(float(x), 10) for x in iso.X_thresholds_],
                "y_thresholds": [round(float(y), 10) for y in iso.y_thresholds_],
            }
    return curves


def _reference_standard_for_age(age_months: float) -> str:
    if age_months <= 60.0:
        return "WHO Child Growth Standards (0-60 months)"
    if age_months <= 228.0:
        return "WHO Growth Reference (5-19 years / 61-228 months)"
    return "WHO Adult BMI Cutoffs (kg/m2)"


def _row_to_input_dict(row: pd.Series, features: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in features:
        out[col] = _clean_json_value(row.get(col))
    return out


def _prepare_X(row_dict: dict[str, Any], track_bundle: dict[str, Any]) -> np.ndarray:
    features = track_bundle["features"]
    df_row = pd.DataFrame([{k: (np.nan if row_dict.get(k) is None else row_dict[k]) for k in features}])[features]
    for col in track_bundle["categorical_features"]:
        df_row[col] = df_row[col].astype(object)
    return track_bundle["preprocessor"].transform(df_row)


def _predict_ml_and_aux(
    row_dict: dict[str, Any],
    track_name: str,
    models_bundle: dict[str, Any],
    lms_tables: dict[str, dict[str, dict[str, float]]],
    muac_override: str | None = None,
) -> dict[str, Any]:
    track = models_bundle["tracks"][track_name]
    age_months = float(row_dict["age_months"])
    sex = str(row_dict["sex"])
    band = "<=60m" if age_months <= 60.0 else ("61-228m" if age_months <= 228.0 else ">228m")
    bb = track["bands"][band]

    X = _prepare_X(row_dict, track)
    pred_bmi = float(bb["bmi_point"].predict(X)[0])
    margin = float(bb["cqr_margin"])
    q10 = float(min(float(bb["bmi_q10"].predict(X)[0]) - margin, pred_bmi))
    q90 = float(max(float(bb["bmi_q90"].predict(X)[0]) + margin, pred_bmi))

    raw_base_probs = bb["base_clf"].predict_proba(X)[0]
    cal_probs = bb["status_clf"].predict_proba(X)[0]
    classes = list(bb["classes"])
    raw_prob_map = {str(c): round(float(p), 8) for c, p in zip(classes, raw_base_probs)}
    cal_prob_map = {str(c): round(float(p), 8) for c, p in zip(classes, cal_probs)}
    ordered_probs = {cls: cal_prob_map.get(cls, 0.0) for cls in WHO_CLASSES}
    multipliers = bb["class_multipliers"]

    who_zscore = (
        round(z, 3)
        if (z := compute_who_bmifa_zscore(pred_bmi, age_months, sex, lms_tables)) is not None
        else None
    )

    if muac_override is not None:
        who_status = "Underweight"
        risk_tier = "NEEDS_ASSESSMENT"
        confidence = 1.0
        low_confidence_flag = False
    else:
        adjusted = {cls: ordered_probs[cls] * float(multipliers.get(cls, 1.0)) for cls in WHO_CLASSES}
        who_status = max(adjusted, key=adjusted.get)  # type: ignore[arg-type]
        confidence = round(float(ordered_probs[who_status]), 4)
        low_confidence_flag = confidence < LOW_CONFIDENCE_THRESHOLD
        if track_name == "standard":
            risk_tier = "AT_RISK" if (low_confidence_flag or who_status in ("Underweight", "Obese")) else WHO_TO_RISK_TIER[who_status]
        else:
            risk_tier = "AT_RISK" if low_confidence_flag else WHO_TO_RISK_TIER[who_status]

    # Auxiliary heads (always use standard features + standard preprocessor)
    std_track = models_bundle["tracks"]["standard"]
    X_std = _prepare_X(row_dict, std_track)
    aux = models_bundle["auxiliary"]
    anaemia_raw = float(aux["anaemia"]["base_clf"].predict_proba(X_std)[0, 1])
    anaemia_prob = float(aux["anaemia"]["cal_clf"].predict_proba(X_std)[0, 1])
    if age_months <= 60.0:
        stunt_raw = float(aux["stunting"]["base_clf"].predict_proba(X_std)[0, 1])
        stunt_prob = float(aux["stunting"]["cal_clf"].predict_proba(X_std)[0, 1])
        waste_raw = float(aux["wasting"]["base_clf"].predict_proba(X_std)[0, 1])
        waste_prob = float(aux["wasting"]["cal_clf"].predict_proba(X_std)[0, 1])
    else:
        stunt_raw = stunt_prob = waste_raw = waste_prob = None

    return {
        "encoded_features": [None if (isinstance(v, float) and math.isnan(v)) else round(float(v), 8) for v in X[0]],
        "expected": {
            "source": "AI_MODEL",
            "model_track": track_name,
            "age_band": band,
            "predicted_bmi": round(pred_bmi, 8),
            "bmi_interval_80pct": [round(q10, 8), round(q90, 8)],
            "who_zscore": who_zscore,
            "who_status": who_status,
            "risk_tier": risk_tier,
            "confidence": round(confidence, 8),
            "low_confidence_flag": low_confidence_flag,
            "raw_class_probabilities": raw_prob_map,
            "class_probabilities": ordered_probs,
            "auxiliary_risks": {
                "stunting_raw_prob": round(stunt_raw, 8) if stunt_raw is not None else None,
                "stunting_prob": round(stunt_prob, 8) if stunt_prob is not None else None,
                "wasting_raw_prob": round(waste_raw, 8) if waste_raw is not None else None,
                "wasting_prob": round(waste_prob, 8) if waste_prob is not None else None,
                "anaemia_raw_prob": round(anaemia_raw, 8),
                "anaemia_prob": round(anaemia_prob, 8),
            },
        },
    }


def _build_direct_who_case(
    row: pd.Series,
    models_bundle: dict[str, Any],
    lms_tables: dict[str, dict[str, dict[str, float]]],
    muac_override: str | None = None,
) -> dict[str, Any]:
    age_months = float(row["age_months"])
    sex = str(row["sex"])
    bmi_target = float(row["bmi"])
    # Synthesize consistent height_cm and weight_kg yielding exact holdout BMI
    if age_months <= 24.0:
        height_cm = round(50.0 + age_months * 1.4, 1)
    elif age_months <= 60.0:
        height_cm = round(84.0 + (age_months - 24.0) * 0.65, 1)
    elif age_months <= 228.0:
        height_cm = round(108.0 + (age_months - 60.0) * 0.35, 1)
    else:
        height_cm = 170.0 if sex == "MALE" else 158.0
    weight_kg = round(bmi_target * ((height_cm / 100.0) ** 2), 2)
    bmi_measured = weight_kg / ((height_cm / 100.0) ** 2)

    who_status_direct, raw_z, _ref = classify_who_status(bmi_measured, age_months, sex, lms_tables)
    who_zscore = round(raw_z, 3) if raw_z is not None else None

    if muac_override is not None:
        who_status = "Underweight"
        risk_tier = "NEEDS_ASSESSMENT"
    else:
        who_status = who_status_direct
        if who_status in ("Underweight", "Obese") or (who_zscore is not None and (who_zscore < -2.0 or who_zscore > 2.0)):
            risk_tier = "NEEDS_ASSESSMENT"
        else:
            risk_tier = WHO_TO_RISK_TIER[who_status]

    raw_inputs = _row_to_input_dict(row, EXTENDED_STANDARD_FEATURES)
    raw_inputs["weight_kg"] = weight_kg
    raw_inputs["height_cm"] = height_cm
    raw_inputs["muac_cm"] = _clean_json_value(row.get("muac_cm"))
    if muac_override == "SAM":
        raw_inputs["muac_cm"] = 11.0
    elif muac_override == "MAM":
        raw_inputs["muac_cm"] = 12.0

    # Auxiliary screening still runs from standard features on direct_who
    std_track = models_bundle["tracks"]["standard"]
    X_std = _prepare_X(raw_inputs, std_track)
    aux = models_bundle["auxiliary"]
    anaemia_prob = float(aux["anaemia"]["cal_clf"].predict_proba(X_std)[0, 1])
    stunt_prob = float(aux["stunting"]["cal_clf"].predict_proba(X_std)[0, 1]) if age_months <= 60.0 else None
    waste_prob = float(aux["wasting"]["cal_clf"].predict_proba(X_std)[0, 1]) if age_months <= 60.0 else None

    bmi_round = round(bmi_measured, 8)
    return {
        "raw_inputs": raw_inputs,
        "encoded_features": None,
        "expected": {
            "source": "WHO_DIRECT",
            "model_track": "direct_who",
            "age_band": "<=60m" if age_months <= 60.0 else ("61-228m" if age_months <= 228.0 else ">228m"),
            "predicted_bmi": bmi_round,
            "bmi_interval_80pct": [bmi_round, bmi_round],
            "who_zscore": who_zscore,
            "who_status": who_status,
            "risk_tier": risk_tier,
            "confidence": 1.0,
            "low_confidence_flag": False,
            "class_probabilities": {cls: (1.0 if cls == who_status else 0.0) for cls in WHO_CLASSES},
            "auxiliary_risks": {
                "stunting_prob": round(stunt_prob, 8) if stunt_prob is not None else None,
                "wasting_prob": round(waste_prob, 8) if waste_prob is not None else None,
                "anaemia_prob": round(anaemia_prob, 8),
            },
        },
    }


def _sample_band_cases(df: pd.DataFrame, band: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    am = df["age_months"]
    if band == "<=60m":
        sub = df[am <= 60.0]
    elif band == "61-228m":
        sub = df[(am > 60.0) & (am <= 228.0)]
    else:
        sub = df[am > 228.0]
    if len(sub) <= n:
        return sub.copy()
    idx = rng.choice(sub.index.to_numpy(), size=n, replace=False)
    return sub.loc[idx].copy()


def export_rust_bundle() -> dict[str, Any]:
    if RUST_BUNDLE_DIR.exists():
        shutil.rmtree(RUST_BUNDLE_DIR)
    RUST_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    models_bundle = joblib.load(MODELS_PATH)
    lms_tables = load_who_lms()

    cat_features: list[str] = models_bundle["shared_categorical_features"]
    shared_cats: list[list[Any]] = models_bundle["shared_categories"]
    categorical_maps = {
        col: {str(val): idx for idx, val in enumerate(cats)}
        for col, cats in zip(cat_features, shared_cats)
    }

    tracks_meta: dict[str, Any] = {}
    for track_name in ("standard", "muac_assisted"):
        track = models_bundle["tracks"][track_name]
        bands_meta: dict[str, Any] = {}
        for band, slug in BAND_SLUGS.items():
            bb = track["bands"][band]
            model_files = {
                "bmi_point": f"models/{track_name}_{slug}_bmi_point.json.gz",
                "bmi_q10": f"models/{track_name}_{slug}_bmi_q10.json.gz",
                "bmi_q90": f"models/{track_name}_{slug}_bmi_q90.json.gz",
                "status_clf": f"models/{track_name}_{slug}_status_clf.json.gz",
            }
            _dump_booster_json_gz(bb["bmi_point"], RUST_BUNDLE_DIR / model_files["bmi_point"])
            _dump_booster_json_gz(bb["bmi_q10"], RUST_BUNDLE_DIR / model_files["bmi_q10"])
            _dump_booster_json_gz(bb["bmi_q90"], RUST_BUNDLE_DIR / model_files["bmi_q90"])
            _dump_booster_json_gz(bb["base_clf"], RUST_BUNDLE_DIR / model_files["status_clf"])

            classes = [str(c) for c in bb["classes"]]
            bands_meta[band] = {
                "slug": slug,
                "model_files": model_files,
                "cqr_margin": round(float(bb["cqr_margin"]), 10),
                "classes": classes,
                "class_multipliers": {str(k): round(float(v), 10) for k, v in bb["class_multipliers"].items()},
                "isotonic_calibrators": _extract_isotonic_curves(bb["status_clf"], classes),
            }

        tracks_meta[track_name] = {
            "features": track["features"],
            "categorical_features": track["categorical_features"],
            "numeric_features": track["numeric_features"],
            "cqr_margin_global": round(float(track["cqr_margin_global"]), 10),
            "cqr_margins_by_band": {k: round(float(v), 10) for k, v in track["cqr_margins_by_band"].items()},
            "bands": bands_meta,
        }

    aux_meta: dict[str, Any] = {}
    for aux_name in ("stunting", "wasting", "anaemia"):
        head = models_bundle["auxiliary"][aux_name]
        model_file = f"models/aux_{aux_name}.json.gz"
        _dump_booster_json_gz(head["base_clf"], RUST_BUNDLE_DIR / model_file)
        aux_meta[aux_name] = {
            "target": head["target"],
            "model_file": model_file,
            "features": head["features"],
            "applicable_age_months_max": 60.0 if aux_name in ("stunting", "wasting") else None,
            "isotonic_calibrator": _extract_isotonic_curves(head["cal_clf"], ["0", "1"])["positive"],
        }

    metadata = {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "age_bands": {
            "<=60m": {"slug": "under5", "min_months": 0.0, "max_months_inclusive": 60.0},
            "61-228m": {"slug": "youth", "min_months_exclusive": 60.0, "max_months_inclusive": 228.0},
            ">228m": {"slug": "adult", "min_months_exclusive": 228.0, "max_months_inclusive": 1200.0},
        },
        "who_classes": WHO_CLASSES,
        "who_to_risk_tier": WHO_TO_RISK_TIER,
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "known_region_urbanicity": KNOWN_REGION_URBANICITY,
        "guidance_templates": GUIDANCE_TEMPLATES,
        "disclaimer": DISCLAIMER_TEXT,
        "categorical_features": cat_features,
        "categorical_maps": categorical_maps,
        "tracks": tracks_meta,
        "auxiliary": aux_meta,
    }
    with open(RUST_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Build 100 real holdout parity vectors
    df = pd.read_csv(UNIFIED_DATASET_PATH, low_memory=False)
    holdout_all = df[
        df["split_tag"].isin([SPLIT_HOLDOUT_NHANES_21_23, SPLIT_HOLDOUT_DHS_CLUSTER, SPLIT_HOLDOUT_IHDS_CLUSTER])
    ].copy()
    holdout_muac = holdout_all[holdout_all["muac_cm"].notna()].copy()

    rng = np.random.default_rng(RANDOM_STATE)
    vectors: list[dict[str, Any]] = []
    cid = 1

    # 36 Track 1 cases (12 per age band, balanced across NHANES / DHS / IHDS)
    for band in ("<=60m", "61-228m", ">228m"):
        parts = []
        for sp in (SPLIT_HOLDOUT_NHANES_21_23, SPLIT_HOLDOUT_DHS_CLUSTER, SPLIT_HOLDOUT_IHDS_CLUSTER):
            parts.append(_sample_band_cases(holdout_all[holdout_all["split_tag"] == sp], band, 4, rng))
        sub = pd.concat(parts, ignore_index=True)
        for _, row in sub.iterrows():
            raw_in = _row_to_input_dict(row, EXTENDED_STANDARD_FEATURES)
            res = _predict_ml_and_aux(raw_in, "standard", models_bundle, lms_tables)
            vectors.append(
                {
                    "case_id": f"pv_{cid:03d}",
                    "category": "track1",
                    "split_tag": str(row["split_tag"]),
                    "record_id": str(row["record_id"]),
                    "raw_inputs": raw_in,
                    **res,
                }
            )
            cid += 1

    # 36 Track 2 cases (12 per age band from untouched NHANES 2021-2023 MUAC cohort)
    for band in ("<=60m", "61-228m", ">228m"):
        sub = _sample_band_cases(holdout_muac, band, 12, rng)
        for _, row in sub.iterrows():
            raw_in = _row_to_input_dict(row, EXTENDED_MUAC_FEATURES)
            res = _predict_ml_and_aux(raw_in, "muac_assisted", models_bundle, lms_tables)
            vectors.append(
                {
                    "case_id": f"pv_{cid:03d}",
                    "category": "track2",
                    "split_tag": str(row["split_tag"]),
                    "record_id": str(row["record_id"]),
                    "raw_inputs": raw_in,
                    **res,
                }
            )
            cid += 1

    # 18 direct_who cases (6 per age band across NHANES / DHS / IHDS)
    for band in ("<=60m", "61-228m", ">228m"):
        parts = []
        for sp in (SPLIT_HOLDOUT_NHANES_21_23, SPLIT_HOLDOUT_DHS_CLUSTER, SPLIT_HOLDOUT_IHDS_CLUSTER):
            parts.append(_sample_band_cases(holdout_all[holdout_all["split_tag"] == sp], band, 2, rng))
        sub = pd.concat(parts, ignore_index=True)
        for _, row in sub.iterrows():
            d_res = _build_direct_who_case(row, models_bundle, lms_tables)
            vectors.append(
                {
                    "case_id": f"pv_{cid:03d}",
                    "category": "direct_who",
                    "split_tag": str(row["split_tag"]),
                    "record_id": str(row["record_id"]),
                    **d_res,
                }
            )
            cid += 1

    # 10 SAM / MAM override cases (6-59m children: 5 SAM + 5 MAM across ML Track 2 and direct_who)
    u5_eligible = holdout_all[(holdout_all["age_months"] >= 6.0) & (holdout_all["age_months"] < 60.0)].copy()
    override_sample = u5_eligible.sample(n=10, random_state=RANDOM_STATE)
    for i, (_, row) in enumerate(override_sample.iterrows()):
        kind = "SAM" if i < 5 else "MAM"
        if i in (4, 9):
            d_res = _build_direct_who_case(row, models_bundle, lms_tables, muac_override=kind)
            vectors.append(
                {
                    "case_id": f"pv_{cid:03d}",
                    "category": f"{kind.lower()}_override_direct",
                    "split_tag": str(row["split_tag"]),
                    "record_id": str(row["record_id"]),
                    **d_res,
                }
            )
        else:
            raw_in = _row_to_input_dict(row, EXTENDED_MUAC_FEATURES)
            muac_val = round(10.4 + 0.2 * i, 2) if kind == "SAM" else round(11.6 + 0.2 * (i - 5), 2)
            raw_in["muac_cm"] = muac_val
            raw_in["muac_age_ratio"] = round(muac_val / (float(raw_in["age_years"]) + 1.0), 4)
            res = _predict_ml_and_aux(raw_in, "muac_assisted", models_bundle, lms_tables, muac_override=kind)
            vectors.append(
                {
                    "case_id": f"pv_{cid:03d}",
                    "category": f"{kind.lower()}_override_ml",
                    "split_tag": str(row["split_tag"]),
                    "record_id": str(row["record_id"]),
                    "raw_inputs": raw_in,
                    **res,
                }
            )
        cid += 1

    parity_payload = {
        "schema_version": "2.0",
        "count": len(vectors),
        "vectors": vectors,
    }
    with open(RUST_PARITY_PATH, "w", encoding="utf-8") as f:
        json.dump(parity_payload, f, indent=2)

    total_bytes = sum(p.stat().st_size for p in RUST_BUNDLE_DIR.rglob("*") if p.is_file())
    model_count = len(list(RUST_MODELS_DIR.glob("*.json.gz")))
    return {
        "bundle_dir": str(RUST_BUNDLE_DIR),
        "model_files_count": model_count,
        "parity_vectors_count": len(vectors),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
    }


def main() -> None:
    stats = export_rust_bundle()
    print("Exported Rust bundle:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
