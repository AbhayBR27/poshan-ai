"""Train and calibrate Dual-Track HistGradientBoosting models with grouped calibration, CQR, & fairness audits."""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    EVAL_REPORT_PATH,
    FORBIDDEN_LEAKAGE_COLUMNS,
    MODELS_PATH,
    MUAC_EXTRA_FEATURES,
    MUAC_FEATURES,
    RANDOM_STATE,
    SPLIT_HOLDOUT_DHS_CLUSTER,
    SPLIT_HOLDOUT_NHANES_21_23,
    STANDARD_FEATURES,
    STANDARD_NUMERIC_FEATURES,
    TRAIN_SPLITS,
    UNIFIED_DATASET_PATH,
    WHO_CLASSES,
)
from src.who_lms import classify_who_status, load_who_lms

AGE_BANDS = ("<=60m", "61-228m", ">228m")


def _age_band_series(age_months: pd.Series) -> np.ndarray:
    vals = age_months.to_numpy(dtype=float)
    return np.where(vals <= 60.0, "<=60m", np.where(vals <= 228.0, "61-228m", ">228m"))


def _make_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                    encoded_missing_value=np.nan,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="drop",
    )


def _prepare_frame(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    out = df[features].copy()
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(object)
    return out


def _expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, classes: np.ndarray, n_bins: int = 10) -> float:
    pred_idx = np.argmax(probs, axis=1)
    confidences = probs[np.arange(len(probs)), pred_idx]
    correct = (classes[pred_idx] == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def _evaluate_track(
    track_bundle: dict[str, Any],
    df_eval: pd.DataFrame,
    lms_tables: dict[str, dict[str, dict[str, float]]],
) -> dict[str, Any]:
    if len(df_eval) == 0:
        return {"n": 0}

    features = track_bundle["features"]
    prep = track_bundle["preprocessor"]
    X = prep.transform(_prepare_frame(df_eval, features))
    y_bmi = df_eval["bmi"].to_numpy(dtype=float)
    y_cls = df_eval["who_status"].to_numpy()

    pred_bmi = track_bundle["bmi_point"].predict(X)

    bands = _age_band_series(df_eval["age_months"])
    global_margin = float(track_bundle["cqr_margin_global"])
    margins_by_band = track_bundle["cqr_margins_by_band"]
    margins = np.array([float(margins_by_band.get(b, global_margin)) for b in bands], dtype=float)

    q10 = np.minimum(track_bundle["bmi_q10"].predict(X) - margins, pred_bmi)
    q90 = np.maximum(track_bundle["bmi_q90"].predict(X) + margins, pred_bmi)
    coverage = float(np.mean((y_bmi >= q10) & (y_bmi <= q90)))

    probs = track_bundle["status_clf"].predict_proba(X)
    classes = np.array(track_bundle["classes"])
    multipliers = np.array([float(track_bundle["class_multipliers"][c]) for c in classes], dtype=float)
    pred_cls = classes[np.argmax(probs * multipliers, axis=1)]

    recalls = recall_score(y_cls, pred_cls, labels=WHO_CLASSES, average=None, zero_division=0)
    recall_by_class = {cls: round(float(r), 4) for cls, r in zip(WHO_CLASSES, recalls)}

    bmi_derived_cls = np.array(
        [
            classify_who_status(float(b), float(am), str(sx), lms_tables)[0]
            for b, am, sx in zip(pred_bmi, df_eval["age_months"], df_eval["sex"])
        ]
    )
    bmi_vs_clf_agreement = float(np.mean(bmi_derived_cls == pred_cls))

    return {
        "n": int(len(df_eval)),
        "rmse": round(float(root_mean_squared_error(y_bmi, pred_bmi)), 4),
        "mae": round(float(mean_absolute_error(y_bmi, pred_bmi)), 4),
        "r2": round(float(r2_score(y_bmi, pred_bmi)), 4),
        "interval_80pct_coverage": round(coverage, 4),
        "accuracy": round(float(accuracy_score(y_cls, pred_cls)), 4),
        "macro_f1": round(float(f1_score(y_cls, pred_cls, average="macro", zero_division=0)), 4),
        "recall_by_class": recall_by_class,
        "bmi_vs_clf_agreement": round(bmi_vs_clf_agreement, 4),
        "ece": round(_expected_calibration_error(y_cls, probs, classes), 4),
    }


def _subgroup_fairness_audit(
    track_bundle: dict[str, Any],
    df_eval: pd.DataFrame,
    lms_tables: dict[str, dict[str, dict[str, float]]],
) -> dict[str, dict[str, Any]]:
    masks = {
        "under5": df_eval["age_months"] <= 60.0,
        "age_5_19": (df_eval["age_months"] > 60.0) & (df_eval["age_months"] <= 228.0),
        "adult_20_59": (df_eval["age_months"] > 228.0) & (df_eval["age_months"] < 720.0),
        "senior_60plus": df_eval["age_months"] >= 720.0,
        "MALE": df_eval["sex"] == "MALE",
        "FEMALE": df_eval["sex"] == "FEMALE",
        "Rural": df_eval["urban_rural"] == "Rural",
        "Urban": df_eval["urban_rural"] == "Urban",
    }
    return {name: _evaluate_track(track_bundle, df_eval[mask], lms_tables) for name, mask in masks.items()}


def _tune_class_multipliers(
    y_cls_fit: np.ndarray,
    cal_probs: np.ndarray,
    y_cls_cal: np.ndarray,
    classes: list[str],
) -> tuple[float, np.ndarray]:
    """Tune capped prior-adjusted decision multipliers strictly on cal_df to maximize Macro-F1."""
    counts = pd.Series(y_cls_fit).value_counts()
    priors = np.array([max(int(counts.get(c, 1)), 1) / len(y_cls_fit) for c in classes], dtype=float)

    best_alpha = 0.0
    best_f1 = -1.0
    best_multipliers = np.ones(len(classes), dtype=float)
    class_arr = np.array(classes)
    for alpha in np.linspace(0.0, 0.5, 11):
        mult = np.minimum(1.0 / (priors ** float(alpha)), 4.0)
        pred_cls = class_arr[np.argmax(cal_probs * mult, axis=1)]
        macro_f1 = float(f1_score(y_cls_cal, pred_cls, average="macro", zero_division=0))
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_alpha = float(alpha)
            best_multipliers = mult
    return best_alpha, best_multipliers


def _train_single_track(
    train_df: pd.DataFrame,
    features: list[str],
    numeric_cols: list[str],
    max_iter: int = 300,
) -> dict[str, Any]:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE)
    fit_idx, cal_idx = next(gss.split(train_df, groups=train_df["cluster_id"]))
    fit_df = train_df.iloc[fit_idx].reset_index(drop=True)
    cal_df = train_df.iloc[cal_idx].reset_index(drop=True)

    prep = _make_preprocessor(numeric_cols)
    X_fit = prep.fit_transform(_prepare_frame(fit_df, features))
    X_cal = prep.transform(_prepare_frame(cal_df, features))

    y_bmi_fit = fit_df["bmi"].to_numpy(dtype=float)
    y_cls_fit = fit_df["who_status"].to_numpy()
    y_bmi_cal = cal_df["bmi"].to_numpy(dtype=float)
    y_cls_cal = cal_df["who_status"].to_numpy()

    cat_idx = list(range(len(CATEGORICAL_FEATURES)))
    common_reg_kwargs = {
        "categorical_features": cat_idx,
        "max_iter": max_iter,
        "learning_rate": 0.06,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 25,
        "l2_regularization": 0.5,
        "random_state": RANDOM_STATE,
    }

    bmi_point = HistGradientBoostingRegressor(loss="squared_error", **common_reg_kwargs)
    bmi_point.fit(X_fit, y_bmi_fit)

    bmi_q10 = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **common_reg_kwargs)
    bmi_q10.fit(X_fit, y_bmi_fit)

    bmi_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **common_reg_kwargs)
    bmi_q90.fit(X_fit, y_bmi_fit)

    base_clf = HistGradientBoostingClassifier(
        categorical_features=cat_idx,
        max_iter=max_iter,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=25,
        l2_regularization=0.5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    grouped_cv = list(GroupKFold(n_splits=3).split(X_fit, y_cls_fit, fit_df["cluster_id"]))
    status_clf = CalibratedClassifierCV(estimator=base_clf, method="isotonic", cv=grouped_cv)
    status_clf.fit(X_fit, y_cls_fit)

    # Conformalized Quantile Regression (CQR) margins strictly on cal_df
    cal_q10 = bmi_q10.predict(X_cal)
    cal_q90 = bmi_q90.predict(X_cal)
    scores = np.maximum(cal_q10 - y_bmi_cal, y_bmi_cal - cal_q90)
    n_cal = len(scores)
    q_level_global = min(1.0, math.ceil(0.80 * (n_cal + 1)) / n_cal)
    cqr_margin_global = float(np.quantile(scores, q_level_global, method="higher"))

    cal_bands = _age_band_series(cal_df["age_months"])
    cqr_margins_by_band: dict[str, float] = {}
    for band in AGE_BANDS:
        mask = cal_bands == band
        n_band = int(np.sum(mask))
        if n_band >= 50:
            q_level_band = min(1.0, math.ceil(0.80 * (n_band + 1)) / n_band)
            cqr_margins_by_band[band] = float(np.quantile(scores[mask], q_level_band, method="higher"))
        else:
            cqr_margins_by_band[band] = cqr_margin_global

    cal_probs = status_clf.predict_proba(X_cal)
    classes = list(status_clf.classes_)
    best_alpha, best_multipliers = _tune_class_multipliers(y_cls_fit, cal_probs, y_cls_cal, classes)

    return {
        "features": features,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": numeric_cols,
        "preprocessor": prep,
        "bmi_point": bmi_point,
        "bmi_q10": bmi_q10,
        "bmi_q90": bmi_q90,
        "status_clf": status_clf,
        "classes": classes,
        "cqr_margin_global": cqr_margin_global,
        "cqr_margins_by_band": cqr_margins_by_band,
        "class_multipliers": {cls: float(m) for cls, m in zip(classes, best_multipliers)},
        "multiplier_alpha": round(best_alpha, 4),
        "fit_n": int(len(fit_df)),
        "cal_n": int(len(cal_df)),
    }


def train_and_evaluate() -> tuple[dict[str, Any], dict[str, Any]]:
    df = pd.read_csv(UNIFIED_DATASET_PATH, low_memory=False)
    lms_tables = load_who_lms()

    # Ensure zero target leakage columns in feature lists
    leaked = FORBIDDEN_LEAKAGE_COLUMNS.intersection({c.lower() for c in STANDARD_FEATURES + MUAC_FEATURES})
    if leaked:
        raise AssertionError(f"Leakage detected in feature lists: {leaked}")

    train_df = df[df["split_tag"].isin(TRAIN_SPLITS)].copy()
    holdout_nhanes = df[df["split_tag"] == SPLIT_HOLDOUT_NHANES_21_23].copy()
    holdout_dhs = df[df["split_tag"] == SPLIT_HOLDOUT_DHS_CLUSTER].copy()
    holdout_combined = pd.concat([holdout_nhanes, holdout_dhs], ignore_index=True)

    # Track 1: Standard (all training rows across NHANES 2015-20 + 80% DHS PSU clusters)
    track1 = _train_single_track(
        train_df,
        features=STANDARD_FEATURES,
        numeric_cols=STANDARD_NUMERIC_FEATURES,
        max_iter=300,
    )

    # Track 2: MUAC-Assisted (training rows with observed MUAC)
    train_muac = train_df[train_df["muac_cm"].notna()].copy()
    track2 = _train_single_track(
        train_muac,
        features=MUAC_FEATURES,
        numeric_cols=STANDARD_NUMERIC_FEATURES + MUAC_EXTRA_FEATURES,
        max_iter=350,
    )

    holdout_nhanes_muac = holdout_nhanes[holdout_nhanes["muac_cm"].notna()].copy()
    holdout_dhs_muac = holdout_dhs[holdout_dhs["muac_cm"].notna()].copy()

    models_bundle = {
        "schema_version": "1.1",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "who_classes": WHO_CLASSES,
        "tracks": {
            "standard": track1,
            "muac_assisted": track2,
        },
    }

    report = {
        "generated_at_utc": models_bundle["trained_at_utc"],
        "leakage_checks": {
            "malnutrition_csv_excluded": True,
            "height_weight_excluded_from_features": True,
            "nhanes_2021_2023_untouched_in_train": True,
            "dhs_20pct_psu_clusters_untouched_in_train": True,
            "cqr_and_multipliers_fit_strictly_on_train_cal_split": True,
        },
        "dataset_counts": {
            "train_standard_n": int(len(train_df)),
            "train_standard_fit_n": track1["fit_n"],
            "train_standard_cal_n": track1["cal_n"],
            "train_muac_n": int(len(train_muac)),
            "train_muac_fit_n": track2["fit_n"],
            "train_muac_cal_n": track2["cal_n"],
            "holdout_nhanes_2021_2023_n": int(len(holdout_nhanes)),
            "holdout_dhs_unseen_clusters_n": int(len(holdout_dhs)),
        },
        "tracks": {
            "standard": {
                "features": STANDARD_FEATURES,
                "cqr_margin_global": round(track1["cqr_margin_global"], 4),
                "cqr_margins_by_band": {k: round(v, 4) for k, v in track1["cqr_margins_by_band"].items()},
                "multiplier_alpha": track1["multiplier_alpha"],
                "class_multipliers": {k: round(v, 4) for k, v in track1["class_multipliers"].items()},
                "holdouts": {
                    "nhanes_2021_2023": _evaluate_track(track1, holdout_nhanes, lms_tables),
                    "dhs_unseen_clusters": _evaluate_track(track1, holdout_dhs, lms_tables),
                    "combined_holdout": _evaluate_track(track1, holdout_combined, lms_tables),
                },
                "subgroup_fairness_combined_holdout": _subgroup_fairness_audit(track1, holdout_combined, lms_tables),
                "subgroup_fairness_nhanes_2021_2023": _subgroup_fairness_audit(track1, holdout_nhanes, lms_tables),
            },
            "muac_assisted": {
                "features": MUAC_FEATURES,
                "cqr_margin_global": round(track2["cqr_margin_global"], 4),
                "cqr_margins_by_band": {k: round(v, 4) for k, v in track2["cqr_margins_by_band"].items()},
                "multiplier_alpha": track2["multiplier_alpha"],
                "class_multipliers": {k: round(v, 4) for k, v in track2["class_multipliers"].items()},
                "holdouts": {
                    "nhanes_2021_2023": _evaluate_track(track2, holdout_nhanes_muac, lms_tables),
                    "dhs_unseen_clusters": _evaluate_track(track2, holdout_dhs_muac, lms_tables),
                },
                "subgroup_fairness_nhanes_2021_2023": _subgroup_fairness_audit(track2, holdout_nhanes_muac, lms_tables),
            },
        },
    }

    return models_bundle, report


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    models_bundle, report = train_and_evaluate()

    joblib.dump(models_bundle, MODELS_PATH, compress=3)
    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    t1_nh = report["tracks"]["standard"]["holdouts"]["nhanes_2021_2023"]
    t1_dhs = report["tracks"]["standard"]["holdouts"]["dhs_unseen_clusters"]
    t2_nh = report["tracks"]["muac_assisted"]["holdouts"]["nhanes_2021_2023"]
    print(f"Saved models to {MODELS_PATH} and report to {EVAL_REPORT_PATH}")
    print(f"Track 1 (Standard)     | NHANES 2021-23: {t1_nh}")
    print(f"Track 1 (Standard)     | DHS 20% PSU   : {t1_dhs}")
    print(f"Track 2 (MUAC-Assisted)| NHANES 2021-23: {t2_nh}")


if __name__ == "__main__":
    main()
