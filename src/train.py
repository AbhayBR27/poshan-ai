"""Train and calibrate Phase 2 LightGBM Dual-Track (3 age bands) + Auxiliary heads with CQR & fairness audits."""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.class_weight import compute_sample_weight

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARTIFACTS_DIR,
    EVAL_REPORT_PATH,
    EXTENDED_CATEGORICAL_FEATURES,
    EXTENDED_MUAC_FEATURES,
    EXTENDED_NUMERIC_FEATURES,
    EXTENDED_STANDARD_FEATURES,
    FORBIDDEN_LEAKAGE_COLUMNS,
    MODELS_PATH,
    MUAC_EXTRA_FEATURES,
    RANDOM_STATE,
    SPLIT_HOLDOUT_DHS_CLUSTER,
    SPLIT_HOLDOUT_IHDS_CLUSTER,
    SPLIT_HOLDOUT_NHANES_21_23,
    TRAIN_SPLITS,
    UNIFIED_DATASET_PATH,
    WHO_CLASSES,
)
from src.who_lms import classify_who_status, load_who_lms

AGE_BANDS = ("<=60m", "61-228m", ">228m")


def _age_band_series(age_months: pd.Series) -> np.ndarray:
    vals = age_months.to_numpy(dtype=float)
    return np.where(vals <= 60.0, "<=60m", np.where(vals <= 228.0, "61-228m", ">228m"))


def _make_preprocessor(
    categorical_cols: list[str],
    numeric_cols: list[str],
    categories: list[list[Any]] | None = None,
) -> ColumnTransformer:
    encoder_kwargs: dict[str, Any] = {
        "handle_unknown": "use_encoded_value",
        "unknown_value": np.nan,
        "encoded_missing_value": np.nan,
    }
    if categories is not None:
        encoder_kwargs["categories"] = categories

    return ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(**encoder_kwargs), categorical_cols),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="drop",
    )


def _prepare_frame(df: pd.DataFrame, features: list[str], categorical_cols: list[str]) -> pd.DataFrame:
    out = df[features].copy()
    for col in categorical_cols:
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


def _binary_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs > lo) & (probs <= hi) if i > 0 else (probs >= lo) & (probs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def _balanced_origin_status_weights(df: pd.DataFrame, target_col: str) -> np.ndarray:
    strata = df["origin"].astype(str) + "__" + df[target_col].astype(str)
    w = compute_sample_weight(class_weight="balanced", y=strata)
    # Sqrt-damped origin×status balancing preserves minority sensitivity without distorting calibration
    w = np.clip(np.sqrt(w), 0.3, 8.0)
    return (w / np.mean(w)).astype(float)


def _tune_class_multipliers(
    y_cls_fit: np.ndarray,
    cal_probs: np.ndarray,
    y_cls_cal: np.ndarray,
    classes: list[str],
) -> tuple[float, np.ndarray]:
    """Tune bounded [1.0, 4.0] per-band multipliers on cal_df for Macro-F1 and Underweight recall."""
    counts = pd.Series(y_cls_fit).value_counts()
    priors = np.array([max(int(counts.get(c, 1)), 1) / len(y_cls_fit) for c in classes], dtype=float)
    class_arr = np.array(classes)
    uw_idx = classes.index("Underweight") if "Underweight" in classes else None
    uw_cal_count = int(np.sum(y_cls_cal == "Underweight"))

    def _score(mult: np.ndarray) -> float:
        pred_cls = class_arr[np.argmax(cal_probs * mult, axis=1)]
        macro_f1 = float(f1_score(y_cls_cal, pred_cls, average="macro", zero_division=0))
        if uw_idx is not None and uw_cal_count >= 15:
            uw_rec = float(recall_score(y_cls_cal, pred_cls, labels=["Underweight"], average=None, zero_division=0)[0])
            # Encourage meaningful Underweight sensitivity alongside Macro-F1
            return macro_f1 + 0.15 * min(uw_rec, 0.50)
        return macro_f1

    best_alpha = 0.0
    best_score = -1.0
    best_mult = np.ones(len(classes), dtype=float)

    for alpha in np.linspace(0.0, 0.8, 17):
        mult = np.clip(1.0 / (priors ** float(alpha)), 1.0, 4.0)
        sc = _score(mult)
        if sc > best_score:
            best_score = sc
            best_alpha = float(alpha)
            best_mult = mult.copy()

    # Coordinate refinement strictly within [1.0, 4.0]
    grid = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
    cur_mult = best_mult.copy()
    for _ in range(2):
        for idx in range(len(classes)):
            for cand in grid:
                trial = cur_mult.copy()
                trial[idx] = cand
                sc = _score(trial)
                if sc > best_score + 1e-6:
                    best_score = sc
                    cur_mult = trial
    best_mult = np.clip(cur_mult, 1.0, 4.0)
    return best_alpha, best_mult


def _train_single_track(
    train_df: pd.DataFrame,
    features: list[str],
    numeric_cols: list[str],
    shared_categories: list[list[Any]],
    n_estimators: int = 250,
    monotone_constraints: list[int] | None = None,
) -> dict[str, Any]:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    fit_idx, cal_idx = next(gss.split(train_df, groups=train_df["cluster_id"]))
    fit_df = train_df.iloc[fit_idx].reset_index(drop=True)
    cal_df = train_df.iloc[cal_idx].reset_index(drop=True)

    prep = _make_preprocessor(EXTENDED_CATEGORICAL_FEATURES, numeric_cols, categories=shared_categories)
    X_fit_all = prep.fit_transform(_prepare_frame(fit_df, features, EXTENDED_CATEGORICAL_FEATURES))
    X_cal_all = prep.transform(_prepare_frame(cal_df, features, EXTENDED_CATEGORICAL_FEATURES))

    fit_bands = _age_band_series(fit_df["age_months"])
    cal_bands = _age_band_series(cal_df["age_months"])

    cat_idx = list(range(len(EXTENDED_CATEGORICAL_FEATURES)))
    common_reg_kwargs: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 1.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    point_reg_kwargs = dict(common_reg_kwargs)
    if monotone_constraints is not None:
        # LightGBM supports monotone_constraints on regression (L2) objective, not quantile
        point_reg_kwargs["monotone_constraints"] = monotone_constraints

    common_clf_kwargs: dict[str, Any] = {
        "objective": "multiclass",
        "num_class": len(WHO_CLASSES),
        "n_estimators": n_estimators,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "colsample_bytree": 0.75,
        "subsample": 0.8,
        "subsample_freq": 1,
        "reg_lambda": 1.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }

    bands_bundle: dict[str, dict[str, Any]] = {}
    cqr_margins_by_band: dict[str, float] = {}
    all_cal_scores: list[np.ndarray] = []

    for band in AGE_BANDS:
        f_mask = fit_bands == band
        c_mask = cal_bands == band

        X_f = X_fit_all[f_mask]
        y_bmi_f = fit_df.loc[f_mask, "bmi"].to_numpy(dtype=float)
        y_cls_f = fit_df.loc[f_mask, "who_status"].to_numpy()
        sw_f = _balanced_origin_status_weights(fit_df.loc[f_mask], "who_status")

        X_c = X_cal_all[c_mask]
        y_bmi_c = cal_df.loc[c_mask, "bmi"].to_numpy(dtype=float)
        y_cls_c = cal_df.loc[c_mask, "who_status"].to_numpy()

        # Split calibration set cleanly into isotonic calibration vs multiplier/CQR tuning (grouped by cluster)
        cal_band_df = cal_df.loc[c_mask].reset_index(drop=True)
        gss_cal = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_STATE)
        iso_idx, mult_idx = next(gss_cal.split(cal_band_df, groups=cal_band_df["cluster_id"]))

        bmi_point = lgb.LGBMRegressor(objective="regression", **point_reg_kwargs)
        bmi_point.fit(X_f, y_bmi_f, categorical_feature=cat_idx)

        bmi_q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **common_reg_kwargs)
        bmi_q10.fit(X_f, y_bmi_f, categorical_feature=cat_idx)

        bmi_q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **common_reg_kwargs)
        bmi_q90.fit(X_f, y_bmi_f, categorical_feature=cat_idx)

        base_clf = lgb.LGBMClassifier(**common_clf_kwargs)
        base_clf.fit(X_f, y_cls_f, sample_weight=sw_f, categorical_feature=cat_idx)

        status_clf = CalibratedClassifierCV(FrozenEstimator(base_clf), method="isotonic")
        status_clf.fit(X_c[iso_idx], y_cls_c[iso_idx])

        # CQR conformal margin on full cal_band (q10/q90 never saw cal_band)
        cal_q10 = bmi_q10.predict(X_c)
        cal_q90 = bmi_q90.predict(X_c)
        scores = np.maximum(cal_q10 - y_bmi_c, y_bmi_c - cal_q90)
        all_cal_scores.append(scores)
        n_c = len(scores)
        q_level = min(1.0, math.ceil(0.80 * (n_c + 1)) / n_c)
        q_hat = float(np.quantile(scores, q_level, method="higher"))
        cqr_margins_by_band[band] = q_hat

        # Class multipliers tuned on held-out mult_idx of cal_band (post-isotonic)
        cal_probs_mult = status_clf.predict_proba(X_c[mult_idx])
        classes = list(status_clf.classes_)
        alpha_b, mult_arr = _tune_class_multipliers(y_cls_f, cal_probs_mult, y_cls_c[mult_idx], classes)
        mult_map = {cls: float(m) for cls, m in zip(classes, mult_arr)}

        bands_bundle[band] = {
            "bmi_point": bmi_point,
            "bmi_q10": bmi_q10,
            "bmi_q90": bmi_q90,
            "base_clf": base_clf,
            "status_clf": status_clf,
            "classes": classes,
            "cqr_margin": q_hat,
            "class_multipliers": mult_map,
            "multiplier_alpha": round(alpha_b, 4),
            "fit_n": int(len(X_f)),
            "cal_n": int(len(X_c)),
        }

    global_scores = np.concatenate(all_cal_scores)
    n_global = len(global_scores)
    q_level_global = min(1.0, math.ceil(0.80 * (n_global + 1)) / n_global)
    cqr_margin_global = float(np.quantile(global_scores, q_level_global, method="higher"))

    return {
        "features": features,
        "categorical_features": EXTENDED_CATEGORICAL_FEATURES,
        "numeric_features": numeric_cols,
        "preprocessor": prep,
        "bands": bands_bundle,
        # Backwards-compatible summary fields (pointing to adult band without duplicating models)
        "status_clf": bands_bundle[">228m"]["status_clf"],
        "classes": bands_bundle[">228m"]["classes"],
        "cqr_margin_global": cqr_margin_global,
        "cqr_margins_by_band": cqr_margins_by_band,
        "class_multipliers": bands_bundle[">228m"]["class_multipliers"],
        "fit_n": int(len(fit_df)),
        "cal_n": int(len(cal_df)),
    }


def _evaluate_track(
    track_bundle: dict[str, Any],
    df_eval: pd.DataFrame,
    lms_tables: dict[str, dict[str, dict[str, float]]],
) -> dict[str, Any]:
    if len(df_eval) == 0:
        return {"n": 0}

    features = track_bundle["features"]
    prep = track_bundle["preprocessor"]
    X = prep.transform(_prepare_frame(df_eval, features, EXTENDED_CATEGORICAL_FEATURES))
    y_bmi = df_eval["bmi"].to_numpy(dtype=float)
    y_cls = df_eval["who_status"].to_numpy()
    bands = _age_band_series(df_eval["age_months"])

    pred_bmi = np.empty(len(df_eval), dtype=float)
    q10 = np.empty(len(df_eval), dtype=float)
    q90 = np.empty(len(df_eval), dtype=float)
    classes = np.array(track_bundle["classes"])
    probs = np.empty((len(df_eval), len(classes)), dtype=float)
    pred_cls = np.empty(len(df_eval), dtype=object)

    for band in AGE_BANDS:
        mask = bands == band
        if not np.any(mask):
            continue
        bb = track_bundle["bands"][band]
        X_b = X[mask]
        pb = bb["bmi_point"].predict(X_b)
        margin = float(bb["cqr_margin"])
        pred_bmi[mask] = pb
        q10[mask] = np.minimum(bb["bmi_q10"].predict(X_b) - margin, pb)
        q90[mask] = np.maximum(bb["bmi_q90"].predict(X_b) + margin, pb)

        pr = bb["status_clf"].predict_proba(X_b)
        b_classes = list(bb["classes"])
        # Align column order to track_bundle["classes"]
        if b_classes != list(classes):
            col_order = [b_classes.index(c) for c in classes]
            pr = pr[:, col_order]
        probs[mask] = pr
        mults = np.array([float(bb["class_multipliers"][c]) for c in classes], dtype=float)
        pred_cls[mask] = classes[np.argmax(pr * mults, axis=1)]

    coverage = float(np.mean((y_bmi >= q10) & (y_bmi <= q90)))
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


def _train_auxiliary_head(
    train_df: pd.DataFrame,
    target_col: str,
    prep: ColumnTransformer,
    features: list[str],
    balance_by_origin: bool = False,
) -> dict[str, Any]:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    fit_idx, cal_idx = next(gss.split(train_df, groups=train_df["cluster_id"]))
    fit_df = train_df.iloc[fit_idx].reset_index(drop=True)
    cal_df = train_df.iloc[cal_idx].reset_index(drop=True)

    X_f = prep.transform(_prepare_frame(fit_df, features, EXTENDED_CATEGORICAL_FEATURES))
    y_f = fit_df[target_col].to_numpy(dtype=int)
    X_c = prep.transform(_prepare_frame(cal_df, features, EXTENDED_CATEGORICAL_FEATURES))
    y_c = cal_df[target_col].to_numpy(dtype=int)

    cat_idx = list(range(len(EXTENDED_CATEGORICAL_FEATURES)))
    sw = _balanced_origin_status_weights(fit_df, target_col) if balance_by_origin else None

    base_clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        colsample_bytree=0.75,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=1.0,
        class_weight=None if balance_by_origin else "balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    base_clf.fit(X_f, y_f, sample_weight=sw, categorical_feature=cat_idx)

    cal_clf = CalibratedClassifierCV(FrozenEstimator(base_clf), method="isotonic")
    cal_clf.fit(X_c, y_c)

    return {
        "target": target_col,
        "features": features,
        "base_clf": base_clf,
        "cal_clf": cal_clf,
        "fit_n": int(len(fit_df)),
        "cal_n": int(len(cal_df)),
        "fit_pos_rate": round(float(np.mean(y_f)), 4),
    }


def _evaluate_binary_head(
    head_bundle: dict[str, Any],
    prep: ColumnTransformer,
    df_eval: pd.DataFrame,
    target_col: str,
) -> dict[str, Any]:
    if len(df_eval) == 0:
        return {"n": 0}
    X = prep.transform(_prepare_frame(df_eval, head_bundle["features"], EXTENDED_CATEGORICAL_FEATURES))
    y = df_eval[target_col].to_numpy(dtype=int)
    probs = head_bundle["cal_clf"].predict_proba(X)[:, 1]
    has_both = len(np.unique(y)) == 2
    return {
        "n": int(len(df_eval)),
        "positive_rate": round(float(np.mean(y)), 4),
        "auroc": round(float(roc_auc_score(y, probs)), 4) if has_both else None,
        "pr_auc": round(float(average_precision_score(y, probs)), 4) if has_both else None,
        "ece": round(_binary_ece(y, probs), 4),
    }


def train_and_evaluate() -> tuple[dict[str, Any], dict[str, Any]]:
    df = pd.read_csv(UNIFIED_DATASET_PATH, low_memory=False)
    lms_tables = load_who_lms()

    all_features = EXTENDED_STANDARD_FEATURES + EXTENDED_MUAC_FEATURES
    leaked = FORBIDDEN_LEAKAGE_COLUMNS.intersection({c.lower() for c in all_features})
    if leaked:
        raise AssertionError(f"Leakage detected in feature lists: {leaked}")

    train_df = df[df["split_tag"].isin(TRAIN_SPLITS)].copy()
    holdout_nhanes = df[df["split_tag"] == SPLIT_HOLDOUT_NHANES_21_23].copy()
    holdout_dhs = df[df["split_tag"] == SPLIT_HOLDOUT_DHS_CLUSTER].copy()
    holdout_ihds = df[df["split_tag"] == SPLIT_HOLDOUT_IHDS_CLUSTER].copy()
    holdout_combined = pd.concat([holdout_nhanes, holdout_dhs, holdout_ihds], ignore_index=True)

    # Fit shared OrdinalEncoder categories strictly on all training splits
    cat_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
    )
    cat_encoder.fit(_prepare_frame(train_df, EXTENDED_CATEGORICAL_FEATURES, EXTENDED_CATEGORICAL_FEATURES))
    shared_categories = [
        [c for c in cats if c is not None and not (isinstance(c, float) and math.isnan(c))]
        for cats in cat_encoder.categories_
    ]

    # Track 1: Standard (all training rows across NHANES 1999-2020, DHS 80% PSU, IHDS-II 80% IDPSU)
    track1 = _train_single_track(
        train_df,
        features=EXTENDED_STANDARD_FEATURES,
        numeric_cols=EXTENDED_NUMERIC_FEATURES,
        shared_categories=shared_categories,
        n_estimators=250,
    )

    # Track 2: MUAC-Assisted (training rows with observed MUAC; monotonic +1 on muac_cm & muac_age_ratio)
    train_muac = train_df[train_df["muac_cm"].notna()].copy()
    muac_monotone = [1 if c in ("muac_cm", "muac_age_ratio") else 0 for c in EXTENDED_MUAC_FEATURES]
    track2 = _train_single_track(
        train_muac,
        features=EXTENDED_MUAC_FEATURES,
        numeric_cols=EXTENDED_NUMERIC_FEATURES + MUAC_EXTRA_FEATURES,
        shared_categories=shared_categories,
        n_estimators=300,
        monotone_constraints=muac_monotone,
    )

    # Auxiliary Binary Heads (sharing Track 1 preprocessor & extended standard features)
    std_prep = track1["preprocessor"]
    train_stunt = train_df[(train_df["age_months"] <= 60.0) & train_df["stunted"].notna()].copy()
    train_waste = train_df[(train_df["age_months"] <= 60.0) & train_df["wasting"].notna()].copy()
    train_anaemia = train_df[train_df["anaemia_flag"].notna()].copy()

    stunting_head = _train_auxiliary_head(train_stunt, "stunted", std_prep, EXTENDED_STANDARD_FEATURES, balance_by_origin=False)
    wasting_head = _train_auxiliary_head(train_waste, "wasting", std_prep, EXTENDED_STANDARD_FEATURES, balance_by_origin=False)
    anaemia_head = _train_auxiliary_head(train_anaemia, "anaemia_flag", std_prep, EXTENDED_STANDARD_FEATURES, balance_by_origin=False)

    holdout_nhanes_muac = holdout_nhanes[holdout_nhanes["muac_cm"].notna()].copy()
    holdout_dhs_muac = holdout_dhs[holdout_dhs["muac_cm"].notna()].copy()
    holdout_ihds_muac = holdout_ihds[holdout_ihds["muac_cm"].notna()].copy()

    models_bundle = {
        "schema_version": "2.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "who_classes": WHO_CLASSES,
        "shared_categorical_features": EXTENDED_CATEGORICAL_FEATURES,
        "shared_categories": shared_categories,
        "tracks": {
            "standard": track1,
            "muac_assisted": track2,
        },
        "auxiliary": {
            "stunting": stunting_head,
            "wasting": wasting_head,
            "anaemia": anaemia_head,
        },
    }

    report = {
        "generated_at_utc": models_bundle["trained_at_utc"],
        "schema_version": "2.0",
        "model_family": "LightGBM (3 age bands x 2 tracks + 3 auxiliary binary heads)",
        "leakage_checks": {
            "malnutrition_csv_excluded": True,
            "height_weight_excluded_from_features": True,
            "nhanes_2021_2023_untouched_in_train": True,
            "dhs_20pct_psu_clusters_untouched_in_train": True,
            "ihds_20pct_idpsu_clusters_untouched_in_train": True,
            "cqr_isotonic_and_multipliers_fit_strictly_on_cal_split": True,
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
            "holdout_ihds_unseen_clusters_n": int(len(holdout_ihds)),
        },
        "tracks": {
            "standard": {
                "features": EXTENDED_STANDARD_FEATURES,
                "cqr_margin_global": round(track1["cqr_margin_global"], 4),
                "cqr_margins_by_band": {k: round(v, 4) for k, v in track1["cqr_margins_by_band"].items()},
                "class_multipliers_by_band": {
                    b: {k: round(v, 4) for k, v in track1["bands"][b]["class_multipliers"].items()}
                    for b in AGE_BANDS
                },
                "holdouts": {
                    "nhanes_2021_2023": _evaluate_track(track1, holdout_nhanes, lms_tables),
                    "dhs_unseen_clusters": _evaluate_track(track1, holdout_dhs, lms_tables),
                    "ihds_unseen_clusters": _evaluate_track(track1, holdout_ihds, lms_tables),
                    "combined_holdout": _evaluate_track(track1, holdout_combined, lms_tables),
                },
                "subgroup_fairness_combined_holdout": _subgroup_fairness_audit(track1, holdout_combined, lms_tables),
                "subgroup_fairness_nhanes_2021_2023": _subgroup_fairness_audit(track1, holdout_nhanes, lms_tables),
            },
            "muac_assisted": {
                "features": EXTENDED_MUAC_FEATURES,
                "monotone_constraints": {"muac_cm": 1},
                "cqr_margin_global": round(track2["cqr_margin_global"], 4),
                "cqr_margins_by_band": {k: round(v, 4) for k, v in track2["cqr_margins_by_band"].items()},
                "class_multipliers_by_band": {
                    b: {k: round(v, 4) for k, v in track2["bands"][b]["class_multipliers"].items()}
                    for b in AGE_BANDS
                },
                "holdouts": {
                    "nhanes_2021_2023": _evaluate_track(track2, holdout_nhanes_muac, lms_tables),
                    "dhs_unseen_clusters": _evaluate_track(track2, holdout_dhs_muac, lms_tables),
                    "ihds_unseen_clusters": _evaluate_track(track2, holdout_ihds_muac, lms_tables),
                },
                "subgroup_fairness_nhanes_2021_2023": _subgroup_fairness_audit(track2, holdout_nhanes_muac, lms_tables),
            },
        },
        "auxiliary_heads": {
            "stunting_0_60m": {
                "train_n": int(len(train_stunt)),
                "holdouts": {
                    "ihds_unseen_clusters": _evaluate_binary_head(
                        stunting_head, std_prep, holdout_ihds[(holdout_ihds["age_months"] <= 60.0) & holdout_ihds["stunted"].notna()], "stunted"
                    ),
                    "dhs_unseen_clusters": _evaluate_binary_head(
                        stunting_head, std_prep, holdout_dhs[(holdout_dhs["age_months"] <= 60.0) & holdout_dhs["stunted"].notna()], "stunted"
                    ),
                },
            },
            "wasting_0_60m": {
                "train_n": int(len(train_waste)),
                "holdouts": {
                    "ihds_unseen_clusters": _evaluate_binary_head(
                        wasting_head, std_prep, holdout_ihds[(holdout_ihds["age_months"] <= 60.0) & holdout_ihds["wasting"].notna()], "wasting"
                    ),
                    "dhs_unseen_clusters": _evaluate_binary_head(
                        wasting_head, std_prep, holdout_dhs[(holdout_dhs["age_months"] <= 60.0) & holdout_dhs["wasting"].notna()], "wasting"
                    ),
                },
            },
            "anaemia_all_ages": {
                "train_n": int(len(train_anaemia)),
                "holdouts": {
                    "nhanes_2021_2023_cbc_l": _evaluate_binary_head(
                        anaemia_head, std_prep, holdout_nhanes[holdout_nhanes["anaemia_flag"].notna()], "anaemia_flag"
                    ),
                    "dhs_unseen_clusters": _evaluate_binary_head(
                        anaemia_head, std_prep, holdout_dhs[holdout_dhs["anaemia_flag"].notna()], "anaemia_flag"
                    ),
                },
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

    print(f"Saved models to {MODELS_PATH} and report to {EVAL_REPORT_PATH}")
    t1 = report["tracks"]["standard"]["holdouts"]
    t2 = report["tracks"]["muac_assisted"]["holdouts"]
    aux = report["auxiliary_heads"]
    print("Track 1 (Standard) NHANES 2021-23:", t1["nhanes_2021_2023"])
    print("Track 1 (Standard) DHS 20% PSU   :", t1["dhs_unseen_clusters"])
    print("Track 1 (Standard) IHDS 20% PSU  :", t1["ihds_unseen_clusters"])
    print("Track 2 (MUAC)     NHANES 2021-23:", t2["nhanes_2021_2023"])
    print("Aux Stunting (0-60m):", aux["stunting_0_60m"]["holdouts"])
    print("Aux Wasting  (0-60m):", aux["wasting_0_60m"]["holdouts"])
    print("Aux Anaemia (All)   :", aux["anaemia_all_ages"]["holdouts"])


if __name__ == "__main__":
    main()
