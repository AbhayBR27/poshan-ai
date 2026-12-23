"""Central configuration, feature contracts, WHO cutoffs, and non-diagnostic templates."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

WHO_LMS_PATH = ARTIFACTS_DIR / "who_lms_bmi_0_228m.json"
UNIFIED_DATASET_PATH = ARTIFACTS_DIR / "unified_nutrition_dataset.csv"
MODELS_PATH = ARTIFACTS_DIR / "poshan_models.joblib"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"
COMMUNITY_PATTERNS_PATH = ARTIFACTS_DIR / "community_patterns.json"

RANDOM_STATE = 42

# Train / holdout split tags (enforced across prepare_data.py and train.py)
SPLIT_TRAIN_NHANES_15_16 = "train_nhanes_2015_2016"
SPLIT_TRAIN_NHANES_17_20 = "train_nhanes_2017_2020"
SPLIT_TRAIN_DHS = "train_dhs"
SPLIT_HOLDOUT_NHANES_21_23 = "holdout_temporal_nhanes_2021_2023"
SPLIT_HOLDOUT_DHS_CLUSTER = "holdout_cluster_dhs"

TRAIN_SPLITS = {
    SPLIT_TRAIN_NHANES_15_16,
    SPLIT_TRAIN_NHANES_17_20,
    SPLIT_TRAIN_DHS,
}

# Canonical model feature contracts (ZERO height/weight features allowed)
CATEGORICAL_FEATURES = [
    "sex",
    "region",
    "urban_rural",
    "dietary_diversity",
    "food_security_tier",
    "activity_level",
]

STANDARD_NUMERIC_FEATURES = [
    "age_months",
    "age_years",
    "wealth_quintile",
    "household_size",
    "improved_water",
    "improved_sanitation",
]

STANDARD_FEATURES = CATEGORICAL_FEATURES + STANDARD_NUMERIC_FEATURES

MUAC_EXTRA_FEATURES = [
    "muac_cm",
    "muac_age_ratio",
]

MUAC_FEATURES = STANDARD_FEATURES + MUAC_EXTRA_FEATURES

FORBIDDEN_LEAKAGE_COLUMNS = {
    "height_cm",
    "weight_kg",
    "bmxwt",
    "bmxht",
    "bmxbmi",
    "hc2",
    "hc3",
    "ha2",
    "ha3",
    "ha40",
    "hw2",
    "hw3",
}

WHO_CLASSES = ["Underweight", "Normal", "Overweight", "Obese"]

WHO_TO_RISK_TIER = {
    "Underweight": "NEEDS_ASSESSMENT",
    "Normal": "NORMAL",
    "Overweight": "AT_RISK",
    "Obese": "NEEDS_ASSESSMENT",
}

LOW_CONFIDENCE_THRESHOLD = 0.55

DISCLAIMER_TEXT = (
    "Community nutrition screening support only — not a medical or clinical diagnosis. "
    "Refer individuals with warning signs to a qualified health facility."
)

GUIDANCE_TEMPLATES = {
    "SAM_OVERRIDE": (
        "Priority referral: MUAC is below 11.5 cm (WHO severe acute malnutrition threshold). "
        "Refer immediately to the nearest health facility or Nutrition Rehabilitation Centre for direct clinical assessment."
    ),
    "MAM_OVERRIDE": (
        "Priority follow-up: MUAC is between 11.5 cm and 12.4 cm (WHO moderate acute malnutrition threshold). "
        "Refer to a health worker for supplementary nutrition support and 2-week growth monitoring."
    ),
    "LOW_CONFIDENCE": (
        "Low model confidence: Screening inputs fall near category boundaries or lack anthropometric detail. "
        "Perform direct height, weight, or MUAC measurement before making nutrition decisions."
    ),
    "ESTIMATE_ONLY": (
        "Estimate only (no direct body measurement): add MUAC or Weight & Height before referring for clinical assessment."
    ),
    "Underweight": (
        "Suggested: Refer for direct anthropometric check, nutrition counseling, and frequent growth follow-up."
    ),
    "Normal": (
        "Suggested: Maintain balanced diet with pulses, seasonal greens, and routine growth monitoring."
    ),
    "Overweight": (
        "Suggested: Encourage balanced portions, dietary diversity, regular physical activity, and routine follow-up."
    ),
    "Obese": (
        "Suggested: Refer to a community health centre for direct BMI confirmation and structured lifestyle guidance."
    ),
}

# Known rural/urban hints for app block names
KNOWN_REGION_URBANICITY = {
    "Sundarpur Block": "Rural",
    "Kalyanpur Rural": "Rural",
    "Nandigram East": "Rural",
    "Rampur Sector 2": "Urban",
}
