"""Extract WHO 0-228 month Boys & Girls BMI-for-age LMS tables and verify against DHS hc73."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pypdf import PdfReader
from scipy.stats import pearsonr

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ARTIFACTS_DIR, DATA_RAW_DIR, WHO_LMS_PATH

_PDF_ROW_RE = re.compile(
    r"(\d+\s*:\s*\d+)\s+(\d+)\s*†?\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(0\.\d+)\s+"
    r"(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)"
)


def _extract_pdf_lms(pdf_path: Path) -> dict[int, dict[str, float]]:
    """Parse Month -> {L, M, S} from a WHO BMI-for-age z-scores PDF."""
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    # Normalize internal newlines/multiple spaces so wrapped rows (e.g. month 24†) match cleanly
    normalized = re.sub(r"\s+", " ", full_text)
    rows: dict[int, dict[str, float]] = {}
    for match in _PDF_ROW_RE.finditer(normalized):
        month = int(match.group(2))
        rows[month] = {
            "L": float(match.group(3)),
            "M": float(match.group(4)),
            "S": float(match.group(5)),
        }
    if not rows:
        raise ValueError(f"No LMS rows parsed from {pdf_path}")
    return rows


def _extract_xlsx_lms(xlsx_path: Path) -> dict[int, dict[str, float]]:
    """Parse Month -> {L, M, S} from an official WHO LMS Excel workbook."""
    df = pd.read_excel(xlsx_path)
    required = {"Month", "L", "M", "S"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns {required - set(df.columns)} in {xlsx_path}")
    rows: dict[int, dict[str, float]] = {}
    for _, row in df.iterrows():
        month = int(row["Month"])
        rows[month] = {
            "L": float(row["L"]),
            "M": float(row["M"]),
            "S": float(row["S"]),
        }
    return rows


def build_who_lms_tables() -> dict[str, Any]:
    """Build contiguous 0-228 month LMS tables for MALE and FEMALE."""
    boys_0_2 = _extract_pdf_lms(DATA_RAW_DIR / "bmi-boys-0-2-zscores.pdf")
    boys_2_5 = _extract_pdf_lms(DATA_RAW_DIR / "bmi-boys-2-5-zscores.pdf")
    boys_5_19 = _extract_xlsx_lms(DATA_RAW_DIR / "bmi-boys-z-who-2007-exp.xlsx")

    girls_0_2 = _extract_pdf_lms(DATA_RAW_DIR / "bmi-girls-0-2-zscores.pdf")
    girls_2_5_xlsx = _extract_xlsx_lms(DATA_RAW_DIR / "bmi_girls_2-to-5-years_zscores.xlsx")
    girls_2_5_pdf = _extract_pdf_lms(DATA_RAW_DIR / "bmi-girls-2-5-zscores.pdf")
    # Cross-check XLSX vs PDF for girls 2-5y
    for m in range(24, 61):
        if m not in girls_2_5_xlsx or m not in girls_2_5_pdf:
            raise ValueError(f"Missing month {m} in girls 2-5y WHO table")
        if abs(girls_2_5_xlsx[m]["M"] - girls_2_5_pdf[m]["M"]) > 1e-3:
            raise ValueError(f"Mismatch between girls 2-5y XLSX and PDF at month {m}")
    girls_5_19 = _extract_xlsx_lms(DATA_RAW_DIR / "bmi-girls-z-who-2007-exp.xlsx")

    male_table: dict[str, dict[str, float]] = {}
    female_table: dict[str, dict[str, float]] = {}

    for m in range(0, 229):
        if m < 24:
            b_lms = boys_0_2[m]
            g_lms = girls_0_2[m]
        elif m <= 60:
            b_lms = boys_2_5[m]
            g_lms = girls_2_5_xlsx[m]
        else:
            b_lms = boys_5_19[m]
            g_lms = girls_5_19[m]
        male_table[str(m)] = b_lms
        female_table[str(m)] = g_lms

    return {
        "schema_version": "1.0",
        "sources": {
            "boys_0_23m": "bmi-boys-0-2-zscores.pdf",
            "boys_24_60m": "bmi-boys-2-5-zscores.pdf",
            "boys_61_228m": "bmi-boys-z-who-2007-exp.xlsx",
            "girls_0_23m": "bmi-girls-0-2-zscores.pdf",
            "girls_24_60m": "bmi_girls_2-to-5-years_zscores.xlsx",
            "girls_61_228m": "bmi-girls-z-who-2007-exp.xlsx",
        },
        "tables": {
            "MALE": male_table,
            "FEMALE": female_table,
        },
    }


def _lms_to_value(L: float, M: float, S: float, z: float) -> float:
    if abs(L) < 1e-8:
        return M * math.exp(S * z)
    return M * ((1.0 + L * S * z) ** (1.0 / L))


def _interpolate_lms(x_val: float, x_sorted: list[float], table: dict[float, dict[str, float]]) -> tuple[float, float, float]:
    """Linearly interpolate (L, M, S) over sorted numeric keys (Month or Length)."""
    if x_val <= x_sorted[0]:
        row = table[x_sorted[0]]
        return row["L"], row["M"], row["S"]
    if x_val >= x_sorted[-1]:
        row = table[x_sorted[-1]]
        return row["L"], row["M"], row["S"]

    import bisect

    pos = bisect.bisect_left(x_sorted, x_val)
    if x_sorted[pos] == x_val:
        row = table[x_sorted[pos]]
        return row["L"], row["M"], row["S"]
    x_low = x_sorted[pos - 1]
    x_high = x_sorted[pos]
    frac = (x_val - x_low) / (x_high - x_low)
    low = table[x_low]
    high = table[x_high]
    L = low["L"] + frac * (high["L"] - low["L"])
    M = low["M"] + frac * (high["M"] - low["M"])
    S = low["S"] + frac * (high["S"] - low["S"])
    return L, M, S


def _compute_lms_zscore_from_params(value: float, L: float, M: float, S: float) -> float:
    """Compute WHO z-score from L, M, S with standard WHO Anthro |z|>3 tail adjustment."""
    if abs(L) < 1e-8:
        z = math.log(value / M) / S
    else:
        z = (((value / M) ** L) - 1.0) / (L * S)

    if z > 3.0:
        sd3pos = _lms_to_value(L, M, S, 3.0)
        sd23pos = sd3pos - _lms_to_value(L, M, S, 2.0)
        z = 3.0 + (value - sd3pos) / sd23pos
    elif z < -3.0:
        sd3neg = _lms_to_value(L, M, S, -3.0)
        sd23neg = _lms_to_value(L, M, S, -2.0) - sd3neg
        z = -3.0 + (value - sd3neg) / sd23neg

    return float(z)


def compute_who_bmifa_zscore(
    bmi: float,
    age_months: float,
    sex: str,
    lms_tables: dict[str, dict[str, dict[str, float]]],
) -> float | None:
    """Compute WHO BMI-for-age z-score for 0 <= age_months <= 228 with WHO |z|>3 tail adjustment."""
    if bmi is None or not np.isfinite(bmi) or bmi <= 0:
        return None
    if age_months is None or not np.isfinite(age_months) or age_months < 0 or age_months > 228:
        return None

    sex_key = sex.upper()
    if sex_key not in ("MALE", "FEMALE"):
        raise ValueError(f"Unsupported sex '{sex}' for WHO z-score calculation")

    sex_table = lms_tables[sex_key]
    m_low = int(math.floor(age_months))
    m_high = min(228, int(math.ceil(age_months)))
    frac = age_months - m_low

    lms_low = sex_table[str(m_low)]
    lms_high = sex_table[str(m_high)]
    L = lms_low["L"] + frac * (lms_high["L"] - lms_low["L"])
    M = lms_low["M"] + frac * (lms_high["M"] - lms_low["M"])
    S = lms_low["S"] + frac * (lms_high["S"] - lms_low["S"])
    return _compute_lms_zscore_from_params(bmi, L, M, S)


def classify_who_status(
    bmi: float,
    age_months: float,
    sex: str,
    lms_tables: dict[str, dict[str, dict[str, float]]],
) -> tuple[str, float | None, str]:
    """Deterministically classify WHO nutrition status and return (status, zscore, reference_standard)."""
    if age_months <= 60.0:
        z = compute_who_bmifa_zscore(bmi, age_months, sex, lms_tables)
        assert z is not None
        if z < -2.0:
            status = "Underweight"
        elif z <= 2.0:
            status = "Normal"
        elif z <= 3.0:
            status = "Overweight"
        else:
            status = "Obese"
        return status, z, "WHO Child Growth Standards (0–60 months)"

    if age_months <= 228.0:
        z = compute_who_bmifa_zscore(bmi, age_months, sex, lms_tables)
        assert z is not None
        if z < -2.0:
            status = "Underweight"
        elif z <= 1.0:
            status = "Normal"
        elif z <= 2.0:
            status = "Overweight"
        else:
            status = "Obese"
        return status, z, "WHO Growth Reference (5–19 years / 61–228 months)"

    # Adult WHO BMI cutoffs (> 228 months / 19+ years)
    if bmi < 18.5:
        status = "Underweight"
    elif bmi < 25.0:
        status = "Normal"
    elif bmi < 30.0:
        status = "Overweight"
    else:
        status = "Obese"
    return status, None, "WHO Adult BMI Cutoffs (kg/m²)"


def verify_against_dhs_hc73(lms_tables: dict[str, dict[str, dict[str, float]]]) -> dict[str, float | int]:
    """Verify extracted WHO LMS z-scores against official DHS hc73 (BMI-for-age SD * 100)."""
    dhs_path = DATA_RAW_DIR / "ZZPR62FL.DTA"
    pr = pd.read_stata(
        dhs_path,
        convert_categoricals=False,
        columns=["hv104", "hc1", "hc2", "hc3", "hc73"],
    )
    valid = pr[
        pr["hc1"].notna()
        & pr["hc2"].notna()
        & pr["hc3"].notna()
        & pr["hc73"].notna()
        & (pr["hc1"] >= 0)
        & (pr["hc1"] <= 60)
        & (pr["hc2"] < 9000)
        & (pr["hc3"] < 9000)
        & (pr["hc73"] < 9000)
        & pr["hv104"].isin([1, 2])
    ].copy()

    computed_z: list[float] = []
    dhs_z: list[float] = []
    for _, row in valid.iterrows():
        wt_kg = float(row["hc2"]) / 10.0
        ht_m = (float(row["hc3"]) / 10.0) / 100.0
        if ht_m <= 0 or wt_kg <= 0:
            continue
        bmi = wt_kg / (ht_m * ht_m)
        sex = "MALE" if int(row["hv104"]) == 1 else "FEMALE"
        z = compute_who_bmifa_zscore(bmi, float(row["hc1"]), sex, lms_tables)
        if z is not None:
            computed_z.append(z)
            dhs_z.append(float(row["hc73"]) / 100.0)

    r_val, _ = pearsonr(computed_z, dhs_z)
    mae_val = float(np.mean(np.abs(np.array(computed_z) - np.array(dhs_z))))
    if r_val <= 0.99:
        raise AssertionError(f"WHO LMS verification failed: Pearson r={r_val:.5f} <= 0.99")

    return {
        "n_valid_children": len(computed_z),
        "pearson_r": round(float(r_val), 6),
        "mae_zscore": round(mae_val, 4),
    }


def load_who_lms(path: Path = WHO_LMS_PATH) -> dict[str, dict[str, dict[str, float]]]:
    """Load saved WHO LMS JSON tables."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["tables"]


_WHO_0_24M_CSVS: dict[str, dict[str, tuple[str, str]]] = {
    "MALE": {
        "wfa": ("WHO-Boys-Weight-for-age-Percentiles.csv", "Month"),
        "lfa": ("WHO-Boys-Length-for-age-Percentiles.csv", "Month"),
        "wfl": ("WHO-Boys-Weight-for-length-Percentiles.csv", "Length"),
        "hcfa": ("WHO-Boys-Head-Circumference-for-age-Percentiles.csv", "Month"),
    },
    "FEMALE": {
        "wfa": ("WHO-Girls-Weight-for-age Percentiles.csv", "Month"),
        "lfa": ("WHO-Girls-Length-for-age-Percentiles.csv", "Month"),
        "wfl": ("WHO-Girls-Weight-for-length-Percentiles.csv", "Length"),
        "hcfa": ("WHO-Girls-Head-Circumference-for-age-Percentiles.csv", "Month"),
    },
}


def load_who_0_24m_tables(data_dir: Path = DATA_RAW_DIR) -> dict[str, dict[str, tuple[list[float], dict[float, dict[str, float]]]]]:
    """Load WHO 0-24m WFA, LFA, WFL, and HCFA LMS CSV tables if present."""
    loaded: dict[str, dict[str, tuple[list[float], dict[float, dict[str, float]]]]] = {"MALE": {}, "FEMALE": {}}
    for sex, specs in _WHO_0_24M_CSVS.items():
        for metric, (filename, key_col) in specs.items():
            csv_path = data_dir / filename
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            if not {key_col, "L", "M", "S"}.issubset(df.columns):
                continue
            table: dict[float, dict[str, float]] = {}
            for _, r in df.iterrows():
                table[float(r[key_col])] = {
                    "L": float(r["L"]),
                    "M": float(r["M"]),
                    "S": float(r["S"]),
                }
            loaded[sex][metric] = (sorted(table.keys()), table)
    return loaded


def compute_who_0_24m_extra_zscores(
    sex: str,
    age_months: float,
    weight_kg: float | None,
    height_cm: float | None,
    head_circumference_cm: float | None,
    extra_tables: dict[str, dict[str, tuple[list[float], dict[float, dict[str, float]]]]] | None,
) -> dict[str, float | None] | None:
    """Compute WAZ, LAZ, WLZ, and HCZ for 0 <= age_months <= 24 when WHO 0-24m tables exist."""
    if extra_tables is None or age_months < 0 or age_months > 24.0:
        return None
    sex_tables = extra_tables.get(sex.upper(), {})
    if not sex_tables:
        return None

    def _calc(metric: str, x_val: float | None, y_val: float | None) -> float | None:
        if x_val is None or y_val is None or metric not in sex_tables:
            return None
        keys, tbl = sex_tables[metric]
        if x_val < keys[0] or x_val > keys[-1]:
            return None
        L, M, S = _interpolate_lms(x_val, keys, tbl)
        return round(_compute_lms_zscore_from_params(y_val, L, M, S), 3)

    out = {
        "waz": _calc("wfa", age_months, weight_kg),
        "laz": _calc("lfa", age_months, height_cm),
        "wlz": _calc("wfl", height_cm, weight_kg),
        "hcz": _calc("hcfa", age_months, head_circumference_cm),
    }
    if all(v is None for v in out.values()):
        return None
    return out


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_who_lms_tables()
    verification = verify_against_dhs_hc73(payload["tables"])
    payload["dhs_hc73_verification"] = verification

    with open(WHO_LMS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"Saved WHO 0-228m LMS tables to {WHO_LMS_PATH} | "
        f"DHS hc73 verification: n={verification['n_valid_children']}, "
        f"Pearson r={verification['pearson_r']:.6f}, MAE={verification['mae_zscore']:.4f}"
    )


if __name__ == "__main__":
    main()
