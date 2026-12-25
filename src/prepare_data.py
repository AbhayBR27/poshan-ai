"""Harmonize NHANES (1999-2023), DHS (ZZPR62FL + ZZKR62FL), and India IHDS-II (DS0001 + DS0002) with zero leakage."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARTIFACTS_DIR,
    DATA_EXTRA_CSV_DIR,
    DATA_RAW_DIR,
    FORBIDDEN_LEAKAGE_COLUMNS,
    RANDOM_STATE,
    SPLIT_HOLDOUT_DHS_CLUSTER,
    SPLIT_HOLDOUT_IHDS_CLUSTER,
    SPLIT_HOLDOUT_NHANES_21_23,
    SPLIT_TRAIN_DHS,
    SPLIT_TRAIN_IHDS,
    SPLIT_TRAIN_NHANES_15_16,
    SPLIT_TRAIN_NHANES_17_20,
    SPLIT_TRAIN_NHANES_99_14,
    UNIFIED_DATASET_PATH,
)
from src.who_lms import (
    classify_who_status,
    compute_who_anaemia_flag,
    compute_who_haz_zscore,
    compute_who_whz_zscore,
    load_who_haz_whz,
    load_who_lms,
)

PREPARE_STATS_PATH = ARTIFACTS_DIR / "prepare_stats.json"


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xpt":
        return pd.read_sas(path, format="xport", encoding="latin1")
    return pd.read_csv(path, low_memory=False)


def _nhanes_dietary_diversity(dr1: pd.DataFrame, age_years: pd.Series) -> pd.Series:
    """Derive Low/Medium/High dietary diversity across DR1TOT (2003+) and DRXTOT (1999-2002)."""
    if "DR1DRSTZ" in dr1.columns:
        reliable = dr1["DR1DRSTZ"] == 1
        n_foods = dr1.get("DR1TNUMF", pd.Series(np.nan, index=dr1.index))
        fiber = dr1.get("DR1TFIBE", pd.Series(np.nan, index=dr1.index))
        protein = dr1.get("DR1TPROT", pd.Series(np.nan, index=dr1.index))
        vit_c = dr1.get("DR1TVC", pd.Series(np.nan, index=dr1.index))
    else:
        rel_col = "DRDDRSTZ" if "DRDDRSTZ" in dr1.columns else "DRDDRSTS"
        reliable = dr1.get(rel_col, pd.Series(np.nan, index=dr1.index)) == 1
        n_foods = dr1.get("DRXTNUMF", pd.Series(np.nan, index=dr1.index))
        fiber = dr1.get("DRXTFIBE", pd.Series(np.nan, index=dr1.index))
        protein = dr1.get("DRXTPROT", pd.Series(np.nan, index=dr1.index))
        vit_c = dr1.get("DRXTVC", pd.Series(np.nan, index=dr1.index))

    under5 = age_years < 5.0
    n_foods_thr = np.where(under5, 8.0, 12.0)
    fiber_thr = np.where(under5, 6.0, 12.0)
    protein_thr = np.where(under5, 15.0, 45.0)
    vit_c_thr = np.where(under5, 20.0, 45.0)

    has_numf = n_foods.notna()
    score = (
        (n_foods.fillna(-1.0) >= n_foods_thr).astype(float)
        + (fiber >= fiber_thr).astype(float)
        + (protein >= protein_thr).astype(float)
        + (vit_c >= vit_c_thr).astype(float)
    )
    out = pd.Series(np.nan, index=dr1.index, dtype=object)
    # 1999 DRXTOT lacks DRXTNUMF; use 3 nutrient components (0-1=Low, 2=Medium, 3=High)
    valid = reliable & (has_numf | protein.notna())
    out.loc[valid & (score <= 1.0)] = "Low"
    out.loc[valid & (score == 2.0)] = "Medium"
    out.loc[valid & (score >= 3.0)] = "High"
    return out


def _nhanes_food_security(fsq: pd.DataFrame) -> pd.Series:
    """Harmonize NHANES food security across FSDHH (2003-20) and FSDAD (2003-23); NaN for 1999-2002."""
    raw = fsq["FSDHH"].copy() if "FSDHH" in fsq.columns else pd.Series(np.nan, index=fsq.index, dtype=float)
    if "FSDAD" in fsq.columns:
        raw = raw.fillna(fsq["FSDAD"])
    mapping = {1.0: "High", 2.0: "Marginal", 3.0: "Low", 4.0: "VeryLow"}
    return raw.map(mapping)


def _nhanes_activity_level(paq: pd.DataFrame) -> pd.Series:
    """Harmonize NHANES physical activity across 1999-2006 (PAD200/320), 2007-20 (PAQ650/665), and 2021-23 (PAQ_L)."""
    out = pd.Series(np.nan, index=paq.index, dtype=object)
    if "PAQ650" in paq.columns:
        vig = (paq.get("PAQ605") == 1) | (paq.get("PAQ650") == 1)
        mod = (paq.get("PAQ620") == 1) | (paq.get("PAQ665") == 1)
        answered = paq["PAQ650"].isin([1, 2]) | paq.get("PAQ665", pd.Series(np.nan, index=paq.index)).isin([1, 2])
        out.loc[answered] = "Low"
        out.loc[answered & mod] = "Moderate"
        out.loc[answered & vig] = "High"
    elif "PAD800" in paq.columns:
        # 2021-23 schema (mask NHANES sentinel codes >= 7000 such as 7777 Refused / 9999 Don't Know)
        mod_raw = pd.to_numeric(paq.get("PAD800"), errors="coerce")
        vig_raw = pd.to_numeric(paq.get("PAD820"), errors="coerce")
        sed_raw = pd.to_numeric(paq.get("PAD680"), errors="coerce")
        mod_raw = mod_raw.where(mod_raw < 7000, np.nan)
        vig_raw = vig_raw.where(vig_raw < 7000, np.nan)
        sed_raw = sed_raw.where(sed_raw < 7000, np.nan)

        answered = mod_raw.notna() | vig_raw.notna() | sed_raw.notna()
        mod_min = mod_raw.fillna(0)
        vig_min = vig_raw.fillna(0)
        out.loc[answered] = "Low"
        out.loc[answered & (mod_min >= 30)] = "Moderate"
        out.loc[answered & (vig_min >= 20)] = "High"
    elif "PAD200" in paq.columns:
        vig_raw = pd.to_numeric(paq.get("PAD200"), errors="coerce")
        mod_raw = pd.to_numeric(paq.get("PAD320"), errors="coerce")
        answered = vig_raw.isin([1.0, 2.0, 3.0]) | mod_raw.isin([1.0, 2.0, 3.0])
        out.loc[answered] = "Low"
        out.loc[answered & (mod_raw == 1.0)] = "Moderate"
        out.loc[answered & (vig_raw == 1.0)] = "High"
    return out


def _nhanes_dbq_features(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Extract non-leaky NHANES DBQ signals: ever_breastfed, diet_quality_rating, meals_out_per_week."""
    ever_bf = pd.Series(np.nan, index=df.index, dtype=float)
    if "DBQ010" in df.columns:
        bf_raw = pd.to_numeric(df["DBQ010"], errors="coerce")
        ever_bf.loc[bf_raw == 1.0] = 1.0
        ever_bf.loc[bf_raw == 2.0] = 0.0

    diet_rating = pd.Series(np.nan, index=df.index, dtype=object)
    if "DBQ700" in df.columns:
        rating_map = {1.0: "Excellent", 2.0: "VeryGood", 3.0: "Good", 4.0: "Fair", 5.0: "Poor"}
        diet_rating = pd.to_numeric(df["DBQ700"], errors="coerce").map(rating_map)

    meals_out = pd.Series(np.nan, index=df.index, dtype=float)
    if "DBD895" in df.columns:
        m_raw = pd.to_numeric(df["DBD895"], errors="coerce")
        m_raw = m_raw.where(m_raw != 5555.0, 21.0)
        meals_out = m_raw.where((m_raw >= 0.0) & (m_raw <= 21.0), np.nan)

    return ever_bf, diet_rating, meals_out


def _load_nhanes_cycle(
    demo_path: Path,
    bmx_path: Path,
    dr1_path: Path,
    fsq_path: Path,
    paq_path: Path,
    cbc_path: Path,
    dbq_path: Path,
    split_tag: str,
    source_name: str,
) -> pd.DataFrame:
    demo = _read_table(demo_path)
    bmx = _read_table(bmx_path)[["SEQN", "BMXBMI", "BMXARMC"]]
    dr1 = _read_table(dr1_path)
    fsq = _read_table(fsq_path)
    paq = _read_table(paq_path)
    cbc_raw = _read_table(cbc_path)
    cbc = cbc_raw[["SEQN", "LBXHGB"]] if "LBXHGB" in cbc_raw.columns else cbc_raw[["SEQN"]].assign(LBXHGB=np.nan)
    dbq_raw = _read_table(dbq_path)
    dbq_keep = [c for c in ["SEQN", "DBQ010", "DBQ700", "DBD895"] if c in dbq_raw.columns]
    dbq = dbq_raw[dbq_keep]

    df = (
        demo.merge(bmx, on="SEQN", how="inner")
        .merge(dr1, on="SEQN", how="left")
        .merge(fsq, on="SEQN", how="left")
        .merge(paq, on="SEQN", how="left")
        .merge(cbc, on="SEQN", how="left")
        .merge(dbq, on="SEQN", how="left")
    )

    df = df[df["BMXBMI"].notna() & (df["BMXBMI"] > 7.0) & (df["BMXBMI"] < 85.0)].copy()

    def _num_col(col_name: str) -> pd.Series:
        if col_name in df.columns:
            return pd.to_numeric(df[col_name], errors="coerce")
        return pd.Series(np.nan, index=df.index, dtype=float)

    age_yr = _num_col("RIDAGEYR")
    age_mn = _num_col("RIDAGEMN")
    ex_agm = _num_col("RIDEXAGM")
    age_months = ex_agm.fillna(age_mn).fillna(age_yr * 12.0 + 6.0)
    age_years = age_months / 12.0

    sex = df["RIAGENDR"].map({1.0: "MALE", 2.0: "FEMALE"})
    pir = _num_col("INDFMPIR")
    wealth_q = pd.Series(np.nan, index=df.index, dtype=float)
    valid_pir = pir.notna() & (pir >= 0)
    wealth_q.loc[valid_pir] = np.select(
        [
            pir.loc[valid_pir] < 1.0,
            pir.loc[valid_pir] < 2.0,
            pir.loc[valid_pir] < 3.0,
            pir.loc[valid_pir] < 4.5,
        ],
        [1.0, 2.0, 3.0, 4.0],
        default=5.0,
    )

    hh_size = _num_col("DMDHHSIZ")
    muac_cm = pd.to_numeric(df["BMXARMC"], errors="coerce")
    muac_cm = muac_cm.where((muac_cm >= 7.0) & (muac_cm <= 65.0), np.nan)

    hb_vals = _num_col("LBXHGB")
    anaemia_flags = [
        compute_who_anaemia_flag(float(hb) if pd.notna(hb) else None, float(am) if pd.notna(am) else None, str(sx))
        for hb, am, sx in zip(hb_vals, age_months, sex)
    ]
    ever_bf, diet_rating, meals_out = _nhanes_dbq_features(df)

    out = pd.DataFrame(
        {
            "record_id": f"{source_name}_" + df["SEQN"].astype(int).astype(str),
            "origin": "NHANES",
            "dataset_source": source_name,
            "split_tag": split_tag,
            "cluster_id": f"{source_name}_"
            + df["SDMVSTRA"].fillna(0).astype(int).astype(str)
            + "_"
            + df["SDMVPSU"].fillna(0).astype(int).astype(str),
            "age_months": age_months.round(2),
            "age_years": age_years.round(3),
            "sex": sex,
            "region": "US_NHANES",
            "urban_rural": "Urban",
            "dietary_diversity": _nhanes_dietary_diversity(df, age_years),
            "food_groups_count": np.nan,
            "diet_quality_rating": diet_rating,
            "meals_out_per_week": meals_out.round(1),
            "ever_breastfed": ever_bf,
            "wealth_quintile": wealth_q,
            "household_size": hh_size,
            "food_security_tier": _nhanes_food_security(df),
            "improved_water": 1.0,
            "improved_sanitation": 1.0,
            "activity_level": _nhanes_activity_level(df),
            "illness_fever": np.nan,
            "illness_cough": np.nan,
            "illness_diarrhea": np.nan,
            "recent_illness": np.nan,
            "muac_cm": muac_cm.round(2),
            "muac_age_ratio": (muac_cm / (age_years + 1.0)).round(4),
            "bmi": pd.to_numeric(df["BMXBMI"], errors="coerce").round(3),
            "stunted": np.nan,
            "wasting": np.nan,
            "anaemia_flag": pd.Series(anaemia_flags, dtype=float),
        }
    )
    out = out[out["sex"].isin(["MALE", "FEMALE"]) & out["age_months"].notna() & (out["age_months"] >= 0)].reset_index(drop=True)
    return out


def _dhs_improved_water(series: pd.Series) -> pd.Series:
    improved_codes = {10, 11, 12, 13, 20, 21, 30, 31, 41, 51, 71}
    unimproved_codes = {32, 40, 42, 43, 61, 62, 96}
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out.loc[series.isin(improved_codes)] = 1.0
    out.loc[series.isin(unimproved_codes)] = 0.0
    return out


def _dhs_improved_sanitation(series: pd.Series) -> pd.Series:
    improved_codes = {10, 11, 12, 13, 14, 15, 21, 22, 41}
    unimproved_codes = {20, 23, 30, 31, 42, 43, 96}
    out = pd.Series(np.nan, index=series.index, dtype=float)
    out.loc[series.isin(improved_codes)] = 1.0
    out.loc[series.isin(unimproved_codes)] = 0.0
    return out


def _dhs_child_dietary_diversity(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Compute WHO IYCF 7-food-group score (0..7) and Low/Medium/High tier."""
    def _yes(col: str) -> pd.Series:
        return df.get(col, pd.Series(np.nan, index=df.index)) == 1

    any_answered = pd.Series(False, index=df.index)
    for c in ["v414e", "v414f", "v414g", "v414h", "v414i", "v414j", "v414k", "v414l", "v414o", "v414p"]:
        if c in df.columns:
            any_answered = any_answered | df[c].isin([0, 1])

    fg1 = _yes("v414e") | _yes("v414f") | _yes("v412a")
    fg2 = _yes("v414o")
    fg3 = _yes("v411") | _yes("v411a") | _yes("v414p") | _yes("v414v")
    fg4 = _yes("v414h") | _yes("v414m") | _yes("v414n")
    fg5 = _yes("v414g")
    fg6 = _yes("v414i") | _yes("v414j") | _yes("v414k")
    fg7 = _yes("v414l")
    score = (
        fg1.astype(int) + fg2.astype(int) + fg3.astype(int) + fg4.astype(int)
        + fg5.astype(int) + fg6.astype(int) + fg7.astype(int)
    )

    tier = pd.Series(np.nan, index=df.index, dtype=object)
    tier.loc[any_answered & (score <= 2)] = "Low"
    tier.loc[any_answered & (score.isin([3, 4]))] = "Medium"
    tier.loc[any_answered & (score >= 5)] = "High"
    fg_count = pd.Series(np.nan, index=df.index, dtype=float)
    fg_count.loc[any_answered] = score.loc[any_answered].astype(float)
    return tier, fg_count


def _dhs_child_illness(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    def _flag(col: str) -> pd.Series:
        raw = df.get(col, pd.Series(np.nan, index=df.index))
        out = pd.Series(np.nan, index=df.index, dtype=float)
        out.loc[raw == 0] = 0.0
        out.loc[raw.isin([1, 2])] = 1.0
        return out

    diarr = _flag("h11")
    fever = _flag("h22")
    cough = _flag("h31")
    any_valid = diarr.notna() | fever.notna() | cough.notna()
    recent = pd.Series(np.nan, index=df.index, dtype=object)
    recent.loc[any_valid] = "NoIllness"
    recent.loc[cough == 1.0] = "Cough"
    recent.loc[fever == 1.0] = "Fever"
    recent.loc[diarr == 1.0] = "Diarrhea"
    return fever, cough, diarr, recent


def _load_dhs(haz_whz_tables: dict[str, Any]) -> pd.DataFrame:
    pr_cols = [
        "hhid", "hvidx", "hv001", "hv002", "hv021", "hv024", "hv025", "hv009",
        "hv201", "hv205", "hv270", "hv104", "hv105",
        "ha1", "ha40", "ha53", "hb1", "hb40", "hb53",
        "hc1", "hc2", "hc3", "hc53", "hc70", "hc72", "hc73",
    ]
    kr_cols = [
        "v001", "v002", "b16", "v404", "v411", "v411a", "v412a",
        "v414e", "v414f", "v414g", "v414h", "v414i", "v414j",
        "v414k", "v414l", "v414m", "v414n", "v414o", "v414p", "v414v",
        "h11", "h22", "h31",
    ]
    pr = pd.read_stata(DATA_RAW_DIR / "ZZPR62FL.DTA", convert_categoricals=False, columns=pr_cols)
    kr = pd.read_stata(DATA_RAW_DIR / "ZZKR62FL.DTA", convert_categoricals=False, columns=kr_cols)
    kr_dedup = kr.dropna(subset=["b16"]).drop_duplicates(subset=["v001", "v002", "b16"])

    # 1) DHS Children 0-59 months
    children = pr[
        pr["hc1"].notna()
        & pr["hc2"].notna()
        & pr["hc3"].notna()
        & (pr["hc1"] >= 0)
        & (pr["hc1"] < 60)
        & (pr["hc2"] < 9000)
        & (pr["hc3"] < 9000)
        & (pr["hc73"].fillna(0) < 9000)
        & pr["hv104"].isin([1, 2])
    ].copy()
    children = children.merge(
        kr_dedup,
        left_on=["hv001", "hv002", "hvidx"],
        right_on=["v001", "v002", "b16"],
        how="left",
    )
    wt_kg = children["hc2"] / 10.0
    ht_cm = children["hc3"] / 10.0
    child_bmi = wt_kg / ((ht_cm / 100.0) ** 2)
    ch_diet_tier, ch_fg_count = _dhs_child_dietary_diversity(children)
    ch_fever, ch_cough, ch_diarr, ch_recent = _dhs_child_illness(children)

    ch_bf = pd.Series(np.nan, index=children.index, dtype=float)
    if "v404" in children.columns:
        ch_bf.loc[children["v404"] == 1] = 1.0
        ch_bf.loc[children["v404"] == 0] = 0.0

    ch_hb = children["hc53"].where(children["hc53"] < 990, np.nan) / 10.0
    ch_sex = children["hv104"].map({1: "MALE", 2: "FEMALE"})
    ch_age_m = children["hc1"].astype(float)
    ch_anaemia = [
        compute_who_anaemia_flag(float(hb) if pd.notna(hb) else None, float(am), str(sx))
        for hb, am, sx in zip(ch_hb, ch_age_m, ch_sex)
    ]

    ch_stunted = []
    ch_wasting = []
    for wt, ht, am, sx in zip(wt_kg, ht_cm, ch_age_m, ch_sex):
        hz = compute_who_haz_zscore(float(ht), float(am), str(sx), haz_whz_tables)
        wz = compute_who_whz_zscore(float(wt), float(ht), float(am), str(sx), haz_whz_tables)
        ch_stunted.append(float(hz < -2.0) if hz is not None else np.nan)
        ch_wasting.append(float(wz < -2.0) if wz is not None else np.nan)

    children_df = pd.DataFrame(
        {
            "record_id": "DHS_C_" + children["hv001"].astype(int).astype(str) + "_" + children["hv002"].astype(int).astype(str) + "_" + children["hvidx"].astype(int).astype(str),
            "origin": "DHS",
            "dataset_source": "DHS_ZZ62_CHILD",
            "cluster_num": children["hv021"].astype(int),
            "cluster_id": "DHS_" + children["hv021"].astype(int).astype(str),
            "age_months": ch_age_m.round(2),
            "age_years": (ch_age_m / 12.0).round(3),
            "sex": ch_sex,
            "region": "DHS_Region_" + children["hv024"].astype(int).astype(str),
            "urban_rural": children["hv025"].map({1: "Urban", 2: "Rural"}),
            "dietary_diversity": ch_diet_tier,
            "food_groups_count": ch_fg_count,
            "diet_quality_rating": np.nan,
            "meals_out_per_week": np.nan,
            "ever_breastfed": ch_bf,
            "wealth_quintile": children["hv270"].astype(float),
            "household_size": children["hv009"].astype(float),
            "food_security_tier": np.nan,
            "improved_water": _dhs_improved_water(children["hv201"]),
            "improved_sanitation": _dhs_improved_sanitation(children["hv205"]),
            "activity_level": np.nan,
            "illness_fever": ch_fever,
            "illness_cough": ch_cough,
            "illness_diarrhea": ch_diarr,
            "recent_illness": ch_recent,
            "muac_cm": np.nan,
            "muac_age_ratio": np.nan,
            "bmi": child_bmi.round(3),
            "stunted": pd.Series(ch_stunted, dtype=float),
            "wasting": pd.Series(ch_wasting, dtype=float),
            "anaemia_flag": pd.Series(ch_anaemia, dtype=float),
        }
    )

    # 2) DHS Women 15-49 years (ha40 = BMI * 100, ha53 = Hb * 10)
    women = pr[
        pr["ha1"].notna()
        & pr["ha40"].notna()
        & (pr["ha1"] >= 15)
        & (pr["ha1"] <= 49)
        & (pr["ha40"] < 9000)
        & (pr["ha40"] >= 1000)
    ].copy()
    women_bmi = women["ha40"] / 100.0
    women_age_m = women["ha1"].astype(float) * 12.0 + 6.0
    wm_hb = women["ha53"].where(women["ha53"] < 990, np.nan) / 10.0
    wm_anaemia = [
        compute_who_anaemia_flag(float(hb) if pd.notna(hb) else None, float(am), "FEMALE")
        for hb, am in zip(wm_hb, women_age_m)
    ]
    women_df = pd.DataFrame(
        {
            "record_id": "DHS_W_" + women["hv001"].astype(int).astype(str) + "_" + women["hv002"].astype(int).astype(str) + "_" + women["hvidx"].astype(int).astype(str),
            "origin": "DHS",
            "dataset_source": "DHS_ZZ62_WOMAN",
            "cluster_num": women["hv021"].astype(int),
            "cluster_id": "DHS_" + women["hv021"].astype(int).astype(str),
            "age_months": women_age_m.round(2),
            "age_years": (women_age_m / 12.0).round(3),
            "sex": "FEMALE",
            "region": "DHS_Region_" + women["hv024"].astype(int).astype(str),
            "urban_rural": women["hv025"].map({1: "Urban", 2: "Rural"}),
            "dietary_diversity": np.nan,
            "food_groups_count": np.nan,
            "diet_quality_rating": np.nan,
            "meals_out_per_week": np.nan,
            "ever_breastfed": np.nan,
            "wealth_quintile": women["hv270"].astype(float),
            "household_size": women["hv009"].astype(float),
            "food_security_tier": np.nan,
            "improved_water": _dhs_improved_water(women["hv201"]),
            "improved_sanitation": _dhs_improved_sanitation(women["hv205"]),
            "activity_level": np.nan,
            "illness_fever": np.nan,
            "illness_cough": np.nan,
            "illness_diarrhea": np.nan,
            "recent_illness": np.nan,
            "muac_cm": np.nan,
            "muac_age_ratio": np.nan,
            "bmi": women_bmi.round(3),
            "stunted": np.nan,
            "wasting": np.nan,
            "anaemia_flag": pd.Series(wm_anaemia, dtype=float),
        }
    )

    # 3) DHS Men 15-59 years (hb1, hb40, hb53 — previously unused 3,495 records)
    men = pr[
        pr["hb1"].notna()
        & pr["hb40"].notna()
        & (pr["hb1"] >= 15)
        & (pr["hb1"] <= 59)
        & (pr["hb40"] < 9000)
        & (pr["hb40"] >= 1000)
    ].copy()
    men_bmi = men["hb40"] / 100.0
    men_age_m = men["hb1"].astype(float) * 12.0 + 6.0
    mn_hb = men["hb53"].where(men["hb53"] < 990, np.nan) / 10.0
    mn_anaemia = [
        compute_who_anaemia_flag(float(hb) if pd.notna(hb) else None, float(am), "MALE")
        for hb, am in zip(mn_hb, men_age_m)
    ]
    men_df = pd.DataFrame(
        {
            "record_id": "DHS_M_" + men["hv001"].astype(int).astype(str) + "_" + men["hv002"].astype(int).astype(str) + "_" + men["hvidx"].astype(int).astype(str),
            "origin": "DHS",
            "dataset_source": "DHS_ZZ62_MAN",
            "cluster_num": men["hv021"].astype(int),
            "cluster_id": "DHS_" + men["hv021"].astype(int).astype(str),
            "age_months": men_age_m.round(2),
            "age_years": (men_age_m / 12.0).round(3),
            "sex": "MALE",
            "region": "DHS_Region_" + men["hv024"].astype(int).astype(str),
            "urban_rural": men["hv025"].map({1: "Urban", 2: "Rural"}),
            "dietary_diversity": np.nan,
            "food_groups_count": np.nan,
            "diet_quality_rating": np.nan,
            "meals_out_per_week": np.nan,
            "ever_breastfed": np.nan,
            "wealth_quintile": men["hv270"].astype(float),
            "household_size": men["hv009"].astype(float),
            "food_security_tier": np.nan,
            "improved_water": _dhs_improved_water(men["hv201"]),
            "improved_sanitation": _dhs_improved_sanitation(men["hv205"]),
            "activity_level": np.nan,
            "illness_fever": np.nan,
            "illness_cough": np.nan,
            "illness_diarrhea": np.nan,
            "recent_illness": np.nan,
            "muac_cm": np.nan,
            "muac_age_ratio": np.nan,
            "bmi": men_bmi.round(3),
            "stunted": np.nan,
            "wasting": np.nan,
            "anaemia_flag": pd.Series(mn_anaemia, dtype=float),
        }
    )

    dhs = pd.concat([children_df, women_df, men_df], ignore_index=True)
    dhs = dhs[(dhs["bmi"] >= 8.0) & (dhs["bmi"] <= 70.0)].reset_index(drop=True)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    _train_idx, holdout_idx = next(gss.split(dhs, groups=dhs["cluster_num"]))
    dhs["split_tag"] = SPLIT_TRAIN_DHS
    dhs.loc[holdout_idx, "split_tag"] = SPLIT_HOLDOUT_DHS_CLUSTER
    dhs = dhs.drop(columns=["cluster_num"])
    return dhs


def _load_ihds_ii(
    lms_tables: dict[str, dict[str, dict[str, float]]],
    haz_whz_tables: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load India IHDS-II DS0001 + DS0002 with strict WHO biological plausibility filtering and 80/20 IDPSU split."""
    ds1_path = DATA_EXTRA_CSV_DIR / "icpsr_36151__36151-0001-Data.csv"
    ds2_path = DATA_EXTRA_CSV_DIR / "icpsr_36151__36151-0002-Data.csv"
    val_lbl_path = DATA_EXTRA_CSV_DIR / "icpsr_36151__36151-0001-Data__value_labels.csv"

    val_df = pd.read_csv(val_lbl_path)
    state_map: dict[int, str] = {}
    for _, r in val_df[val_df["label_set"] == "STATEID"].iterrows():
        lbl = str(r["label"]).strip()
        parts = lbl.rsplit(" ", 1)
        state_map[int(r["code"])] = parts[0] if len(parts) == 2 and parts[1].isdigit() else lbl

    ds1_cols = [
        "IDHH", "IDPERSON", "STATEID", "IDPSU", "RO3", "RO5",
        "AP5", "AP6", "AP8", "AP9", "URBAN2011", "NPERSONS", "ASSETS",
        "SM4", "SM5", "SM7",
    ]
    ds1_hdr = set(pd.read_csv(ds1_path, nrows=0).columns)
    ds1 = pd.read_csv(ds1_path, usecols=[c for c in ds1_cols if c in ds1_hdr], low_memory=False)

    ds2_cols = [
        "IDHH", "WA1A", "SA4",
        "CO1X", "CO2X", "CO5X", "CO6X", "CO7X", "CO10X", "CO11X", "CO12X", "CO13X", "CO14X", "CO19",
        "AN2A", "AN2B",
    ]
    ds2_hdr = set(pd.read_csv(ds2_path, nrows=0).columns)
    ds2 = pd.read_csv(ds2_path, usecols=[c for c in ds2_cols if c in ds2_hdr], low_memory=False)

    df = ds1.merge(ds2, on="IDHH", how="left")
    n_total_ds1 = len(df)

    ht = pd.to_numeric(df["AP5"], errors="coerce").fillna(pd.to_numeric(df["AP6"], errors="coerce"))
    wt = pd.to_numeric(df["AP8"], errors="coerce").fillna(pd.to_numeric(df["AP9"], errors="coerce"))
    df["ht_cm"] = ht
    df["wt_kg"] = wt
    df["bmi"] = wt / ((ht / 100.0) ** 2)

    has_hw = df["ht_cm"].notna() & df["wt_kg"].notna() & df["RO3"].isin([1, 2]) & df["RO5"].between(0, 100)
    n_with_hw = int(has_hw.sum())
    df = df[has_hw].copy()

    # Basic physical bounds (height >= 45 cm, weight >= 1.5 kg)
    phys_ok = (
        df["ht_cm"].between(45.0, 230.0)
        & df["wt_kg"].between(1.5, 220.0)
        & df["bmi"].between(7.0, 70.0)
        & df["IDPSU"].notna()
    )
    n_dropped_basic_hw = int((~phys_ok).sum())
    df = df[phys_ok].copy()

    df["sex"] = df["RO3"].map({1: "MALE", 2: "FEMALE"})
    df["age_years_raw"] = pd.to_numeric(df["RO5"], errors="coerce")
    df["age_months"] = df["age_years_raw"] * 12.0 + 6.0

    # Strict WHO biological plausibility filtering for children & youth
    from src.who_lms import compute_who_bmifa_zscore

    keep_mask = np.ones(len(df), dtype=bool)
    stunted_arr = np.full(len(df), np.nan, dtype=float)
    wasting_arr = np.full(len(df), np.nan, dtype=float)

    n_dropped_u5_who = 0
    n_dropped_5_19_who = 0

    bmis = df["bmi"].to_numpy(dtype=float)
    hts = df["ht_cm"].to_numpy(dtype=float)
    wts = df["wt_kg"].to_numpy(dtype=float)
    age_ms = df["age_months"].to_numpy(dtype=float)
    sexes = df["sex"].to_numpy()

    for i in range(len(df)):
        am = age_ms[i]
        if am <= 60.0:
            bmiz = compute_who_bmifa_zscore(bmis[i], am, str(sexes[i]), lms_tables)
            haz = compute_who_haz_zscore(hts[i], am, str(sexes[i]), haz_whz_tables)
            whz = compute_who_whz_zscore(wts[i], hts[i], am, str(sexes[i]), haz_whz_tables)
            if (
                bmiz is None
                or haz is None
                or whz is None
                or bmiz < -5.0
                or bmiz > 5.0
                or haz < -6.0
                or haz > 6.0
                or whz < -5.0
                or whz > 5.0
            ):
                keep_mask[i] = False
                n_dropped_u5_who += 1
            else:
                stunted_arr[i] = float(haz < -2.0)
                wasting_arr[i] = float(whz < -2.0)
        elif am <= 228.0:
            bmiz = compute_who_bmifa_zscore(bmis[i], am, str(sexes[i]), lms_tables)
            if bmiz is None or bmiz < -5.0 or bmiz > 5.0:
                keep_mask[i] = False
                n_dropped_5_19_who += 1

    df["stunted"] = stunted_arr
    df["wasting"] = wasting_arr
    df = df[keep_mask].copy().reset_index(drop=True)

    # Wealth quintiles from ASSETS (1..5)
    assets_num = pd.to_numeric(df["ASSETS"], errors="coerce")
    wealth_q = pd.Series(np.nan, index=df.index, dtype=float)
    valid_a = assets_num.notna()
    wealth_q.loc[valid_a] = pd.qcut(assets_num.loc[valid_a].rank(method="first"), 5, labels=[1.0, 2.0, 3.0, 4.0, 5.0]).astype(float)

    # Household WASH
    wa = pd.to_numeric(df.get("WA1A"), errors="coerce")
    imp_water = pd.Series(np.nan, index=df.index, dtype=float)
    imp_water.loc[wa.isin([1, 2, 3, 5, 9, 10])] = 1.0
    imp_water.loc[wa.isin([4, 6, 7, 8, 11])] = 0.0

    sa = pd.to_numeric(df.get("SA4"), errors="coerce")
    imp_san = pd.Series(np.nan, index=df.index, dtype=float)
    imp_san.loc[sa.isin([2, 3, 4])] = 1.0
    imp_san.loc[sa == 1] = 0.0

    # Household 6-group food diversity (grains, pulses, dairy, eggs/meat, veg, fruits/nuts)
    def _pos_any(cols: list[str]) -> pd.Series:
        acc = pd.Series(False, index=df.index)
        for c in cols:
            if c in df.columns:
                acc = acc | (pd.to_numeric(df[c], errors="coerce").fillna(0) > 0)
        return acc

    fg_grains = _pos_any(["CO1X", "CO2X", "CO5X", "CO13X"])
    fg_pulses = _pos_any(["CO6X"])
    fg_dairy = _pos_any(["CO11X", "CO12X", "AN2A"])
    fg_protein = _pos_any(["CO7X", "CO10X", "AN2B"])
    fg_veg = _pos_any(["CO14X"])
    fg_fruit = _pos_any(["CO19"])
    fg_score = (
        fg_grains.astype(int) + fg_pulses.astype(int) + fg_dairy.astype(int)
        + fg_protein.astype(int) + fg_veg.astype(int) + fg_fruit.astype(int)
    )
    any_food_col = df[[c for c in ["CO1X", "CO2X", "CO6X", "CO11X", "CO14X", "CO19"] if c in df.columns]].notna().any(axis=1)
    diet_tier = pd.Series(np.nan, index=df.index, dtype=object)
    diet_tier.loc[any_food_col & (fg_score <= 2)] = "Low"
    diet_tier.loc[any_food_col & (fg_score.isin([3, 4]))] = "Medium"
    diet_tier.loc[any_food_col & (fg_score >= 5)] = "High"
    fg_count = pd.Series(np.nan, index=df.index, dtype=float)
    fg_count.loc[any_food_col] = fg_score.loc[any_food_col].astype(float)

    # Short-term illness (SM4 fever, SM5 cough, SM7 diarrhea)
    def _ill(col: str) -> pd.Series:
        s = pd.to_numeric(df.get(col), errors="coerce")
        out_s = pd.Series(np.nan, index=df.index, dtype=float)
        out_s.loc[s == 0] = 0.0
        out_s.loc[s == 1] = 1.0
        return out_s

    ill_fever = _ill("SM4")
    ill_cough = _ill("SM5")
    ill_diarr = _ill("SM7")
    any_ill_valid = ill_fever.notna() | ill_cough.notna() | ill_diarr.notna()
    recent_ill = pd.Series(np.nan, index=df.index, dtype=object)
    recent_ill.loc[any_ill_valid] = "NoIllness"
    recent_ill.loc[ill_cough == 1.0] = "Cough"
    recent_ill.loc[ill_fever == 1.0] = "Fever"
    recent_ill.loc[ill_diarr == 1.0] = "Diarrhea"

    psu_series = pd.to_numeric(df["IDPSU"], errors="coerce").astype(int)
    rec_id_col = df["IDPERSON"].astype(str) if "IDPERSON" in df.columns else df.index.astype(str)
    state_names = pd.to_numeric(df["STATEID"], errors="coerce").map(state_map).fillna("India_Other")

    ihds_out = pd.DataFrame(
        {
            "record_id": "IHDS2_" + rec_id_col,
            "origin": "IHDS",
            "dataset_source": "INDIA_IHDS_II",
            "cluster_id": "IHDS_" + psu_series.astype(str),
            "age_months": df["age_months"].round(2),
            "age_years": (df["age_months"] / 12.0).round(3),
            "sex": df["sex"],
            "region": state_names,
            "urban_rural": pd.to_numeric(df["URBAN2011"], errors="coerce").map({1: "Urban", 0: "Rural"}),
            "dietary_diversity": diet_tier,
            "food_groups_count": fg_count,
            "diet_quality_rating": np.nan,
            "meals_out_per_week": np.nan,
            "ever_breastfed": np.nan,
            "wealth_quintile": wealth_q,
            "household_size": pd.to_numeric(df["NPERSONS"], errors="coerce"),
            "food_security_tier": np.nan,
            "improved_water": imp_water,
            "improved_sanitation": imp_san,
            "activity_level": np.nan,
            "illness_fever": ill_fever,
            "illness_cough": ill_cough,
            "illness_diarrhea": ill_diarr,
            "recent_illness": recent_ill,
            "muac_cm": np.nan,
            "muac_age_ratio": np.nan,
            "bmi": df["bmi"].round(3),
            "stunted": df["stunted"],
            "wasting": df["wasting"],
            "anaemia_flag": np.nan,
        }
    )

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    _train_idx, holdout_idx = next(gss.split(ihds_out, groups=psu_series))
    ihds_out["split_tag"] = SPLIT_TRAIN_IHDS
    ihds_out.loc[holdout_idx, "split_tag"] = SPLIT_HOLDOUT_IHDS_CLUSTER

    stats = {
        "ds1_total_rows": int(n_total_ds1),
        "with_valid_sex_age_hw_raw": int(n_with_hw),
        "dropped_basic_hw_bounds": int(n_dropped_basic_hw),
        "dropped_u5_who_plausibility": int(n_dropped_u5_who),
        "dropped_5_19_bmiz_plausibility": int(n_dropped_5_19_who),
        "kept_total": int(len(ihds_out)),
        "kept_train": int((ihds_out["split_tag"] == SPLIT_TRAIN_IHDS).sum()),
        "kept_holdout": int((ihds_out["split_tag"] == SPLIT_HOLDOUT_IHDS_CLUSTER).sum()),
        "kept_u5": int((ihds_out["age_months"] <= 60.0).sum()),
    }
    return ihds_out, stats


def build_unified_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    lms_tables = load_who_lms()
    haz_whz_tables = load_who_haz_whz()

    nhanes_specs = [
        (
            DATA_EXTRA_CSV_DIR / "NHANES_1999_DEMO.csv",
            DATA_EXTRA_CSV_DIR / "NHANES_1999_BMX.csv",
            DATA_EXTRA_CSV_DIR / "NHANES_1999_DRXTOT.csv",
            DATA_EXTRA_CSV_DIR / "NHANES_1999_FSQ.csv",
            DATA_EXTRA_CSV_DIR / "NHANES_1999_PAQ.csv",
            DATA_EXTRA_CSV_DIR / "NHANES_1999_LAB25.csv",
            DATA_EXTRA_CSV_DIR / "NHANES_1999_DBQ.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_1999_2000",
        ),
        (
            DATA_EXTRA_CSV_DIR / "DEMO_B.csv",
            DATA_EXTRA_CSV_DIR / "BMX_B.csv",
            DATA_EXTRA_CSV_DIR / "DRXTOT_B.csv",
            DATA_EXTRA_CSV_DIR / "FSQ_B.csv",
            DATA_EXTRA_CSV_DIR / "PAQ_B.csv",
            DATA_EXTRA_CSV_DIR / "L25_B.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_B.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_2001_2002",
        ),
        (
            DATA_EXTRA_CSV_DIR / "DEMO_C.csv",
            DATA_EXTRA_CSV_DIR / "BMX_C.csv",
            DATA_EXTRA_CSV_DIR / "DR1TOT_C.csv",
            DATA_EXTRA_CSV_DIR / "FSQ_C.csv",
            DATA_EXTRA_CSV_DIR / "PAQ_C.csv",
            DATA_EXTRA_CSV_DIR / "L25_C.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_C.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_2003_2004",
        ),
        (
            DATA_EXTRA_CSV_DIR / "DEMO_D.csv",
            DATA_EXTRA_CSV_DIR / "BMX_D.csv",
            DATA_EXTRA_CSV_DIR / "DR1TOT_D.csv",
            DATA_EXTRA_CSV_DIR / "FSQ_D.csv",
            DATA_EXTRA_CSV_DIR / "PAQ_D.csv",
            DATA_EXTRA_CSV_DIR / "CBC_D.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_D.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_2005_2006",
        ),
        (
            DATA_EXTRA_CSV_DIR / "DEMO_E.csv",
            DATA_EXTRA_CSV_DIR / "BMX_E.csv",
            DATA_EXTRA_CSV_DIR / "DR1TOT_E.csv",
            DATA_EXTRA_CSV_DIR / "FSQ_E.csv",
            DATA_EXTRA_CSV_DIR / "PAQ_E.csv",
            DATA_EXTRA_CSV_DIR / "CBC_E.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_E.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_2007_2008",
        ),
        (
            DATA_EXTRA_CSV_DIR / "DEMO_F.csv",
            DATA_EXTRA_CSV_DIR / "BMX_F.csv",
            DATA_EXTRA_CSV_DIR / "DR1TOT_F.csv",
            DATA_EXTRA_CSV_DIR / "FSQ_F.csv",
            DATA_EXTRA_CSV_DIR / "PAQ_F.csv",
            DATA_EXTRA_CSV_DIR / "CBC_F.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_F.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_2009_2010",
        ),
        (
            DATA_EXTRA_CSV_DIR / "DEMO_G.csv",
            DATA_EXTRA_CSV_DIR / "BMX_G.csv",
            DATA_EXTRA_CSV_DIR / "DR1TOT_G.csv",
            DATA_EXTRA_CSV_DIR / "FSQ_G.csv",
            DATA_EXTRA_CSV_DIR / "PAQ_G.csv",
            DATA_EXTRA_CSV_DIR / "CBC_G.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_G.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_2011_2012",
        ),
        (
            DATA_EXTRA_CSV_DIR / "DEMO_H.csv",
            DATA_EXTRA_CSV_DIR / "BMX_H.csv",
            DATA_EXTRA_CSV_DIR / "DR1TOT_H.csv",
            DATA_EXTRA_CSV_DIR / "FSQ_H.csv",
            DATA_EXTRA_CSV_DIR / "PAQ_H.csv",
            DATA_EXTRA_CSV_DIR / "CBC_H.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_H.csv",
            SPLIT_TRAIN_NHANES_99_14,
            "NHANES_2013_2014",
        ),
        (
            DATA_RAW_DIR / "DEMO_I.xpt",
            DATA_RAW_DIR / "BMX_I.xpt",
            DATA_RAW_DIR / "DR1TOT_I.xpt",
            DATA_RAW_DIR / "FSQ_I.xpt",
            DATA_RAW_DIR / "PAQ_I.xpt",
            DATA_EXTRA_CSV_DIR / "CBC_I.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_I.csv",
            SPLIT_TRAIN_NHANES_15_16,
            "NHANES_2015_2016",
        ),
        (
            DATA_RAW_DIR / "P_DEMO.xpt",
            DATA_RAW_DIR / "P_BMX.xpt",
            DATA_RAW_DIR / "P_DR1TOT.xpt",
            DATA_RAW_DIR / "P_FSQ.xpt",
            DATA_RAW_DIR / "P_PAQ.xpt",
            DATA_EXTRA_CSV_DIR / "P_CBC.csv",
            DATA_EXTRA_CSV_DIR / "P_DBQ.csv",
            SPLIT_TRAIN_NHANES_17_20,
            "NHANES_2017_2020",
        ),
        (
            DATA_RAW_DIR / "DEMO_L.xpt",
            DATA_RAW_DIR / "BMX_L.xpt",
            DATA_RAW_DIR / "DR1TOT_L.xpt",
            DATA_RAW_DIR / "FSQ_L.xpt",
            DATA_RAW_DIR / "PAQ_L.xpt",
            DATA_EXTRA_CSV_DIR / "CBC_L.csv",
            DATA_EXTRA_CSV_DIR / "DBQ_L.csv",
            SPLIT_HOLDOUT_NHANES_21_23,
            "NHANES_2021_2023",
        ),
    ]

    frames = [_load_nhanes_cycle(*spec) for spec in nhanes_specs]
    dhs_df = _load_dhs(haz_whz_tables)
    ihds_df, ihds_stats = _load_ihds_ii(lms_tables, haz_whz_tables)
    frames.extend([dhs_df, ihds_df])

    unified = pd.concat(frames, ignore_index=True)

    # Zero leakage guard: assert no raw height/weight/waist/haemoglobin columns survived
    leaked = FORBIDDEN_LEAKAGE_COLUMNS.intersection({c.lower() for c in unified.columns})
    if leaked:
        raise AssertionError(f"Leakage columns detected in unified dataset: {leaked}")

    # Deterministic WHO BMI labeling
    statuses: list[str] = []
    zscores: list[float | None] = []
    standards: list[str] = []
    for bmi, age_m, sex in zip(unified["bmi"], unified["age_months"], unified["sex"]):
        status, z, std = classify_who_status(float(bmi), float(age_m), str(sex), lms_tables)
        statuses.append(status)
        zscores.append(round(z, 4) if z is not None else np.nan)
        standards.append(std)

    unified["who_status"] = statuses
    unified["who_zscore"] = zscores
    unified["reference_standard"] = standards

    stats = {
        "total_rows": int(len(unified)),
        "split_counts": {k: int(v) for k, v in unified["split_tag"].value_counts().to_dict().items()},
        "source_counts": {k: int(v) for k, v in unified["dataset_source"].value_counts().to_dict().items()},
        "who_status_counts": {k: int(v) for k, v in unified["who_status"].value_counts().to_dict().items()},
        "muac_non_null": int(unified["muac_cm"].notna().sum()),
        "stunted_non_null": int(unified["stunted"].notna().sum()),
        "wasting_non_null": int(unified["wasting"].notna().sum()),
        "anaemia_non_null": int(unified["anaemia_flag"].notna().sum()),
        "ihds_hygiene": ihds_stats,
    }
    return unified, stats


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, stats = build_unified_dataset()
    df.to_csv(UNIFIED_DATASET_PATH, index=False)
    with open(PREPARE_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved unified dataset to {UNIFIED_DATASET_PATH} with shape={df.shape}")
    print("\nSplit breakdown:")
    print(df["split_tag"].value_counts().to_string())
    print("\nDataset source breakdown:")
    print(df["dataset_source"].value_counts().to_string())
    print("\nIHDS-II hygiene stats:")
    print(json.dumps(stats["ihds_hygiene"], indent=2))
    print("\nAuxiliary target non-null counts:", {k: stats[k] for k in ("muac_non_null", "stunted_non_null", "wasting_non_null", "anaemia_non_null")})


if __name__ == "__main__":
    main()
