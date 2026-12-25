"""Central configuration, feature contracts, WHO cutoffs, and non-diagnostic templates."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_CSV_DIR = PROJECT_ROOT / "data" / "csv"
DATA_EXTRA_CSV_DIR = PROJECT_ROOT / "data" / "extra_csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

WHO_LMS_PATH = ARTIFACTS_DIR / "who_lms_bmi_0_228m.json"
WHO_HAZ_WHZ_PATH = ARTIFACTS_DIR / "who_lms_haz_whz_0_60m.json"
WHO_0_24M_PATH = ARTIFACTS_DIR / "who_lms_0_24m_extra.json"
UNIFIED_DATASET_PATH = ARTIFACTS_DIR / "unified_nutrition_dataset.csv"
MODELS_PATH = ARTIFACTS_DIR / "poshan_models.joblib"
EVAL_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"
COMMUNITY_PATTERNS_PATH = ARTIFACTS_DIR / "community_patterns.json"

RANDOM_STATE = 42

# Train / holdout split tags (enforced across prepare_data.py and train.py)
SPLIT_TRAIN_NHANES_99_14 = "train_nhanes_1999_2014"
SPLIT_TRAIN_NHANES_15_16 = "train_nhanes_2015_2016"
SPLIT_TRAIN_NHANES_17_20 = "train_nhanes_2017_2020"
SPLIT_TRAIN_DHS = "train_dhs"
SPLIT_TRAIN_IHDS = "train_ihds"
SPLIT_HOLDOUT_NHANES_21_23 = "holdout_temporal_nhanes_2021_2023"
SPLIT_HOLDOUT_DHS_CLUSTER = "holdout_cluster_dhs"
SPLIT_HOLDOUT_IHDS_CLUSTER = "holdout_cluster_ihds"

TRAIN_SPLITS = {
    SPLIT_TRAIN_NHANES_99_14,
    SPLIT_TRAIN_NHANES_15_16,
    SPLIT_TRAIN_NHANES_17_20,
    SPLIT_TRAIN_DHS,
    SPLIT_TRAIN_IHDS,
}

# Canonical model feature contracts (ZERO height/weight/waist/haemoglobin/origin leakage allowed)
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

# Extended non-leaky features prepared in unified_nutrition_dataset.csv for Phase 2 models
EXTENDED_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES + [
    "diet_quality_rating",
    "recent_illness",
]

EXTENDED_NUMERIC_FEATURES = STANDARD_NUMERIC_FEATURES + [
    "food_groups_count",
    "ever_breastfed",
    "meals_out_per_week",
    "illness_fever",
    "illness_cough",
    "illness_diarrhea",
]

EXTENDED_STANDARD_FEATURES = EXTENDED_CATEGORICAL_FEATURES + EXTENDED_NUMERIC_FEATURES
EXTENDED_MUAC_FEATURES = EXTENDED_STANDARD_FEATURES + MUAC_EXTRA_FEATURES

FORBIDDEN_LEAKAGE_COLUMNS = {
    "height_cm",
    "weight_kg",
    "waist_cm",
    "bmxwt",
    "bmxht",
    "bmxwaist",
    "bmxbmi",
    "hc2",
    "hc3",
    "ha2",
    "ha3",
    "ha40",
    "hb2",
    "hb3",
    "hb40",
    "hw2",
    "hw3",
    "ap5",
    "ap6",
    "ap7",
    "ap8",
    "ap9",
    "hb_g_dl",
    "hb_gdl",
    "lbxhgb",
    "ha53",
    "ha56",
    "hb53",
    "hb56",
    "hc53",
    "hc56",
}

MODEL_FORBIDDEN_COLUMNS = FORBIDDEN_LEAKAGE_COLUMNS | {
    "bmi",
    "who_zscore",
    "haz",
    "whz",
    "stunted",
    "wasting",
    "anaemia_flag",
    "who_status",
    "reference_standard",
    "origin",
    "dataset_source",
    "split_tag",
    "cluster_id",
    "record_id",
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

# Known rural/urban hints for app block names and Indian States/UTs (Census 2011 / IHDS-II majority)
KNOWN_REGION_URBANICITY = {
    "Sundarpur Block": "Rural",
    "Kalyanpur Rural": "Rural",
    "Nandigram East": "Rural",
    "Rampur Sector 2": "Urban",
    "Andhra Pradesh": "Rural",
    "Arunachal Pradesh": "Rural",
    "Assam": "Rural",
    "Bihar": "Rural",
    "Chandigarh": "Urban",
    "Chhattisgarh": "Rural",
    "Dadra+Nagar Haveli": "Rural",
    "Dadra & Nagar Haveli": "Rural",
    "Daman & Diu": "Rural",
    "Delhi": "Urban",
    "Goa": "Rural",
    "Gujarat": "Rural",
    "Haryana": "Rural",
    "Himachal Pradesh": "Rural",
    "Jammu & Kashmir": "Rural",
    "Jharkhand": "Rural",
    "Karnataka": "Rural",
    "Kerala": "Urban",
    "Madhya Pradesh": "Rural",
    "Maharashtra": "Rural",
    "Manipur": "Rural",
    "Meghalaya": "Rural",
    "Mizoram": "Rural",
    "Nagaland": "Rural",
    "Orissa": "Rural",
    "Odisha": "Rural",
    "Pondicherry": "Rural",
    "Puducherry": "Rural",
    "Punjab": "Rural",
    "Rajasthan": "Rural",
    "Sikkim": "Urban",
    "Tamil Nadu": "Urban",
    "Telangana": "Rural",
    "Tripura": "Rural",
    "Uttar Pradesh": "Rural",
    "Uttarakhand": "Rural",
    "West Bengal": "Rural",
}
