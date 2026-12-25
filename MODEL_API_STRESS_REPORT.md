# PoshanAI Rust Server — Black-Box Model-via-API Stress Test & Robustness Audit

**Date:** 2026-12-25  
**Target:** `server/target/release/poshanai-server.exe` over live HTTP (`POST /assess` with `X-API-Key`)  
**Runner:** `tests/test_model_api_stress.py` (zero Python ML model imports)  

---

## Executive Summary

All **6 black-box Model-via-API stress suites** passed over live HTTP against the compiled Rust `--release` binary. During testing, a real Track 2 monotonicity gap on `muac_age_ratio` and a JSON key-ordering nondeterminism issue (`HashMap` SipHash) were identified, fixed, re-trained/rebuilt, and re-verified over HTTP.

---

## Pass/Fail Scorecard

| Suite | Result | Observed Details |
|---|---|---|
| **1. Untouched Holdout Evaluation** | **PASS** | `n=1,410` Track 1 (`600` NHANES 21–23, `210` DHS 20% PSU, `600` IHDS 20% PSU) + `n=795` Track 2 + `25` synthetic personas |
| **2. Unknown & Messy Data** | **PASS** | `9/9` dirty/Unicode/mixed-case regions bounded (`BMI` `22.02–22.62`), `7` feature ablations, `3` contradictory profiles |
| **3. Clinical & Seam Stress** | **PASS** | `5/5` SAM/MAM overrides (`8.0–12.49 cm`) enforced over healthy confounders; `3/3` non-overrides clean; max seam jump `0.96`; `8/8` extreme physiological corners `200` |
| **4. Metamorphic & Determinism** | **PASS** | `688` MUAC sweep points (`20` profiles): **`0` monotonicity violations**; Track 2 width (**3.646**) < Track 1 (**6.641**); `20/20` concurrent requests bit-for-bit identical |
| **5. Subgroup Fairness Audit** | **PASS** | Zero coverage flags `< 0.70` across all slices; flagged blind spot in `0–5y` Underweight Recall (`0.0926` Track 1, `0.0` Track 2 — mitigated clinically by 6–59m MUAC SAM/MAM override when MUAC is provided) |
| **6. Physiological OOD (`422`)** | **PASS** | `16/16` impossible inputs (age `-1`/`61m`/`101y`, MUAC `7.9`/`45.1`/`26.1 u5`/`13.9 adult`, weight `0`/`301`, height `29`/`251`, invalid enums) rejected with `422` |

---

## Live HTTP Holdout Metrics (Suite 1)

| Track / Split | n | RMSE | MAE | R² | 80% CQR Cov | Accuracy | Macro-F1 | UW Recall | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Track 1 (`standard`) — Overall** | 1,410 | 4.0424 | 2.7371 | 0.5968 | 0.7589 | 0.5709 | 0.4264 | 0.3566 | 0.0415 |
| └ NHANES 2021–2023 | 600 | 5.1114 | 3.4068 | 0.5591 | 0.7900 | 0.5450 | 0.3611 | 0.0000 | 0.0563 |
| └ DHS 20% PSU | 210 | 2.8089 | 2.1462 | -0.0514 | 0.6667 | 0.6714 | 0.2726 | 0.0400 | 0.1122 |
| └ IHDS 20% PSU | 600 | 3.0844 | 2.2742 | 0.5107 | 0.7600 | 0.5617 | 0.3774 | 0.4425 | 0.0381 |
| **Track 2 (`muac_assisted`) — NHANES 21–23** | 795 | 1.7936 | 1.2277 | 0.9389 | 0.8277 | 0.8189 | 0.7251 | 0.4615 | 0.0195 |

**Auxiliary Screening Heads (Live `/assess`):**
- Stunting (`0–60m`, `n=410`): `AUROC = 0.6666`, `PR-AUC = 0.5933`
- Wasting (`0–60m`, `n=410`): `AUROC = 0.5783`, `PR-AUC = 0.1701`
- Anaemia DHS PSU (`n=173`): `AUROC = 0.6185`, `PR-AUC = 0.8592`
- Anaemia NHANES `CBC_L` (`n=511`): `AUROC = 0.4798`, `PR-AUC = 0.0953`

---

## Subgroup Fairness Table (Suite 5)

| Subgroup | Track 1 `n` | T1 MAE | T1 Cov | T1 Macro-F1 | T1 UW Recall | Track 2 `n` | T2 MAE | T2 Cov | T2 Macro-F1 | T2 UW Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MALE** | 671 | 2.5872 | 0.7705 | 0.4198 | 0.4444 | 373 | 1.2329 | 0.7962 | 0.6327 | 0.1429 |
| **FEMALE** | 739 | 2.8732 | 0.7483 | 0.4243 | 0.2676 | 422 | 1.2231 | 0.8555 | 0.7980 | 0.8333 |
| **0–5y** | 610 | 1.7453 | 0.7377 | 0.2868 | 0.0926 | 235 | 0.6769 | 0.8213 | 0.5173 | 0.0000 |
| **5–19y** | 400 | 2.9545 | 0.7775 | 0.4305 | 0.6250 | 280 | 1.0172 | 0.8357 | 0.7119 | 0.2500 |
| **20–59y** | 260 | 3.7482 | 0.7731 | 0.3483 | 0.3077 | 154 | 1.8679 | 0.8247 | 0.6972 | 0.5000 |
| **60+y** | 140 | 4.5594 | 0.7714 | 0.4310 | 0.5333 | 126 | 1.9403 | 0.8254 | 0.8253 | 1.0000 |
| **Rural** | 447 | 2.0957 | 0.7472 | 0.3541 | 0.4186 | — | — | — | — | — |
| **Urban** | 963 | 3.0348 | 0.7643 | 0.4145 | 0.2632 | 795 | 1.2277 | 0.8277 | 0.7251 | 0.4615 |

*Flagged blind spot:* `0–5y` Track 1 Underweight Recall is `0.0926` (`n_uw=54`), and Track 2 `0–5y` is `0.0` due to sparse NHANES under-5 Underweight training prevalence; clinically mitigated by the deterministic 6–59m WHO MUAC `< 12.5 cm` override when MUAC is measured.

---

## Age-Band Seam Continuity (Suite 3)

| Seam Boundary | Predicted BMI Pair | Absolute Jump | `who_zscore` Behavior |
|---|---|---:|---|
| `5m -> 6m` | `[16.79, 16.79]` | 0.00 | Non-null on both |
| `24m -> 25m` | `[16.44, 16.44]` | 0.00 | Non-null on both |
| `59m -> 60m` | `[15.27, 15.50]` | 0.23 | Non-null on both |
| `60m -> 61m (5.08y)` | `[15.50, 15.41]` | 0.09 | Non-null on both |
| `228m (19y) -> 229m (19.083y)` | `[19.84, 20.80]` | 0.96 | Non-null at `228m`, `null` at `229m` |

---

## Fixes Applied & Re-Verified

1. **Track 2 MUAC Monotonicity Fix (`src/train.py`)**: Applied `monotone_constraints = +1` to **both** `muac_cm` and `muac_age_ratio` (previously only `muac_cm` was constrained, allowing negative splits on `muac_age_ratio` to cause 12 monotonicity violations). Retrained, re-exported `artifacts/rust_bundle/`, and verified **0 violations across 688 sweep points**.
2. **Bit-for-Bit JSON Determinism (`server/src/lib.rs`)**: Replaced `HashMap<String, f64>` with `BTreeMap<String, f64>` on `AssessResponse::class_probabilities` to eliminate SipHash key-order variance across concurrent requests (`20/20` byte-for-bit identical responses).
3. **Physiological MUAC Bounds Tightening (`server/src/lib.rs`)**: Enforced `8.0 <= muac_cm <= 45.0` (`7.9` and `45.1` rejected with `422`, `8.0` and `45.0` accepted as `200`).
4. **Final Verification Runs:** `cargo clippy --all-targets -- -D warnings` (0 warnings), `cargo test --release` (**13/13 passed** in 0.98s), `tests/test_model_api_stress.py` (**6/6 suites passed** in 39.06s), and `pytest -q tests/test_api.py tests/test_model_api_stress.py` (**32/32 passed**).
