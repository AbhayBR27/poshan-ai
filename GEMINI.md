# Project PoshanAI — Python ML & FastAPI Backend Rules

## Goal
Build a leak-free, zero-hallucination multi-dataset nutrition screening ML pipeline and lightweight FastAPI server (`POST /assess`, `GET /community-patterns`, `GET /health`) that connects directly to our Native Kotlin Android app (`http://127.0.0.1:8000`).

## Datasets & Strict Validation Rules
- Raw datasets live in `data/raw/`.
- Use NHANES 2015-2016 (`*_I.xpt`), NHANES 2017-March 2020 (`P_*.xpt`), and DHS (`ZZPR62FL.DTA` + `ZZKR62FL.DTA`, 80% PSU clusters via `GroupShuffleSplit`) for training.
- Keep NHANES 2021-2023 (`*_L.xpt`) 100% UNTOUCHED as the future temporal holdout test set, and the remaining 20% of DHS PSU clusters as an unseen-cluster holdout test set.
- Never use `malnutrition_data (1).csv`. Never include height or weight as model input features (target leakage).
- Use official WHO LMS tables (0-228 months) + WHO Adult BMI cutoffs (20+ years) for deterministic ground-truth labeling.

## Model Architecture (Dual-Track)
- Track 1 (`standard`): Predicts BMI + 80% quantile interval + isotonic-calibrated 4-class WHO status (`Underweight`, `Normal`, `Overweight`, `Obese`) using only demographics, region, dietary diversity, and optional socio/WASH features (native NaN handling via `HistGradientBoosting` or LightGBM).
- Track 2 (`muac_assisted`): Adds optional `muac_cm` + age-normalized MUAC ratio for high-accuracy field screening (target R² ~ 0.88+ on NHANES 2021-2023).
- Member 3 Clustering: Standardized K-Means (`k=4`) over all harmonized records, exporting `artifacts/community_patterns.json` with subgroup-accurate shares (`all`, `rural`, `urban`, `under5`) where every filter sums to 100%.

## Zero-Hallucination & Clinical Guardrails (Mandatory in FastAPI)
- Never use generative text or external LLM APIs; return verified, non-diagnostic template guidance only.
- Enforce physiological OOD rejection (HTTP 422 for age > 60 in MONTHS mode, age > 100 in YEARS mode, MUAC > 26 cm for under-5, or MUAC < 14 cm for adults).
- Enforce deterministic WHO child MUAC safety thresholds for ages 6-59 months: `MUAC < 11.5 cm` (SAM) and `11.5 <= MUAC < 12.5 cm` (MAM) MUST override to `Underweight` / `NEEDS_ASSESSMENT`.
- If calibrated top-class probability < 0.55 (and no WHO MUAC override), set `low_confidence_flag: true` and return low-confidence direct-measurement guidance.

## Android App API Contract
- `POST /assess` accepts: `age`, `age_unit` (`YEARS`|`MONTHS`), `sex` (`FEMALE`|`MALE`), `region`, `dietary_diversity` (`Low`|`Medium`|`High`), plus optional `muac_cm`, `wealth_quintile`, `household_size`, `food_security_tier`, `improved_water`, `improved_sanitation`, `activity_level`.
- Returns: `source` (`"AI_MODEL"`), `model_track`, `predicted_bmi`, `bmi_interval_80pct`, `metric_label`, `who_zscore`, `who_status`, `risk_tier` (`NORMAL`|`AT_RISK`|`NEEDS_ASSESSMENT`), `confidence`, `low_confidence_flag`, `class_probabilities`, `reference_standard`, `key_factors`, `guidance`, `disclaimer`.