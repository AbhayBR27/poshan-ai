"""Harmonize NHANES (2015-16, 2017-20, 2021-23) and DHS (ZZPR62FL + ZZKR62FL) with zero target leakage."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    ARTIFACTS_DIR,
    DATA_RAW_DIR,
    FORBIDDEN_LEAKAGE_COLUMNS,
    RANDOM_STATE,
    SPLIT_HOLDOUT_DHS_CLUSTER,
    SPLIT_HOLDOUT_NHANES_21_23,
    SPLIT_TRAIN_DHS,
    SPLIT_TRAIN_NHANES_15_16,
    SPLIT_TRAIN_NHANES_17_20,
    UNIFIED_DATASET_PATH,
)
from src.who_lms import classify_who_status, load_who_lms


def _nhanes_dietary_diversity(dr1: pd.DataFrame, age_years: pd.Series) -> pd.Series:
    """Derive Low/Medium/High dietary diversity from reliable day-1 NHANES recall using age-aware thresholds."""
    reliable = dr1.get("DR1DRSTZ", pd.Series(np.nan, index=dr1.index)) == 1
    n_foods = dr1.get("DR1TNUMF", pd.Series(np.nan, index=dr1.index))
    fiber = dr1.get("DR1TFIBE", pd.Series(np.nan, index=dr1.index))
    protein = dr1.get("DR1TPROT", pd.Series(np.nan, index=dr1.index))
    vit_c = dr1.get("DR1TVC", pd.Series(np.nan, index=dr1.index))

    under5 = age_years < 5.0
    n_foods_thr = np.where(under5, 8.0, 12.0)
    fiber_thr = np.where(under5, 6.0, 12.0)
    protein_thr = np.where(under5, 15.0, 45.0)
    vit_c_thr = np.where(under5, 20.0, 45.0)

    # Fixed, cycle-independent dietary variety & nutrient density score (0..4)
    score = (
        (n_foods >= n_foods_thr).astype(float)
        + (fiber >= fiber_thr).astype(float)
        + (protein >= protein_thr).astype(float)
        + (vit_c >= vit_c_thr).astype(float)
    )
    out = pd.Series(np.nan, index=dr1.index, dtype=object)
    valid = reliable & n_foods.notna()
    out.loc[valid & (score <= 1.0)] = "Low"
    out.loc[valid & (score == 2.0)] = "Medium"
    out.loc[valid & (score >= 3.0)] = "High"
    return out


def _nhanes_food_security(fsq: pd.DataFrame) -> pd.Series:
    """Harmonize NHANES food security across FSDHH (2015-20) and FSDAD (all cycles)."""
    raw = fsq["FSDHH"].copy() if "FSDHH" in fsq.columns else pd.Series(np.nan, index=fsq.index)
    if "FSDAD" in fsq.columns:
        raw = raw.fillna(fsq["FSDAD"])
    mapping = {1.0: "High", 2.0: "Marginal", 3.0: "Low", 4.0: "VeryLow"}
    return raw.map(mapping)


def _nhanes_activity_level(paq: pd.DataFrame) -> pd.Series:
    """Harmonize NHANES physical activity across PAQ_I/P_PAQ and PAQ_L schemas."""
    out = pd.Series(np.nan, index=paq.index, dtype=object)
    if "PAQ650" in paq.columns:
        # 2015-16 & 2017-20 schema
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
    return out


def _load_nhanes_cycle(
    demo_file: str,
    bmx_file: str,
    dr1_file: str,
    fsq_file: str,
    paq_file: str,
    split_tag: str,
    source_name: str,
) -> pd.DataFrame:
    demo = pd.read_sas(DATA_RAW_DIR / demo_file, format="xport")
    bmx = pd.read_sas(DATA_RAW_DIR / bmx_file, format="xport")
    dr1 = pd.read_sas(DATA_RAW_DIR / dr1_file, format="xport")
    fsq = pd.read_sas(DATA_RAW_DIR / fsq_file, format="xport")
    paq = pd.read_sas(DATA_RAW_DIR / paq_file, format="xport")

    df = (
        demo.merge(bmx[["SEQN", "BMXBMI", "BMXARMC"]], on="SEQN", how="inner")
        .merge(dr1, on="SEQN", how="left")
        .merge(fsq, on="SEQN", how="left")
        .merge(paq, on="SEQN", how="left")
    )

    # Filter valid measured BMI
    df = df[df["BMXBMI"].notna() & (df["BMXBMI"] > 7.0) & (df["BMXBMI"] < 85.0)].copy()

    # Exact age in months (RIDEXAGM -> RIDAGEMN -> RIDAGEYR * 12 + 6)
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

    out = pd.DataFrame(
        {
            "record_id": f"{source_name}_" + df["SEQN"].astype(int).astype(str),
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
            "wealth_quintile": wealth_q,
            "household_size": hh_size,
            "food_security_tier": _nhanes_food_security(df),
            "improved_water": 1.0,
            "improved_sanitation": 1.0,
            "activity_level": _nhanes_activity_level(df),
            "muac_cm": muac_cm.round(2),
            "muac_age_ratio": (muac_cm / (age_years + 1.0)).round(4),
            "bmi": pd.to_numeric(df["BMXBMI"], errors="coerce").round(3),
        }
    )
    out = out[out["sex"].isin(["MALE", "FEMALE"]) & out["age_months"].notna() & (out["age_months"] >= 0)]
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


def _dhs_child_dietary_diversity(df: pd.DataFrame) -> pd.Series:
    """Compute WHO IYCF 7-food-group dietary diversity score -> Low/Medium/High."""
    # Group 1: grains/roots/tubers (v414e, v414f, v412a)
    # Group 2: legumes/nuts (v414o)
    # Group 3: dairy (v411, v411a, v414p, v414v)
    # Group 4: flesh foods (v414h, v414m, v414n)
    # Group 5: eggs (v414g)
    # Group 6: vitamin-A rich fruits & veg (v414i, v414j, v414k)
    # Group 7: other fruits & veg (v414l)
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
    score = fg1.astype(int) + fg2.astype(int) + fg3.astype(int) + fg4.astype(int) + fg5.astype(int) + fg6.astype(int) + fg7.astype(int)

    out = pd.Series(np.nan, index=df.index, dtype=object)
    out.loc[any_answered & (score <= 2)] = "Low"
    out.loc[any_answered & (score.isin([3, 4]))] = "Medium"
    out.loc[any_answered & (score >= 5)] = "High"
    return out


def _load_dhs() -> pd.DataFrame:
    pr_cols = [
        "hhid", "hvidx", "hv001", "hv002", "hv021", "hv024", "hv025", "hv009",
        "hv201", "hv205", "hv270", "hv104", "hv105",
        "ha1", "ha40", "hc1", "hc2", "hc3", "hc73",
    ]
    kr_cols = [
        "v001", "v002", "b16", "v411", "v411a", "v412a",
        "v414e", "v414f", "v414g", "v414h", "v414i", "v414j",
        "v414k", "v414l", "v414m", "v414n", "v414o", "v414p", "v414v",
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
    ht_m = (children["hc3"] / 10.0) / 100.0
    child_bmi = wt_kg / (ht_m * ht_m)
    children_df = pd.DataFrame(
        {
            "record_id": "DHS_C_" + children["hv001"].astype(int).astype(str) + "_" + children["hv002"].astype(int).astype(str) + "_" + children["hvidx"].astype(int).astype(str),
            "dataset_source": "DHS_ZZ62_CHILD",
            "cluster_num": children["hv021"].astype(int),
            "cluster_id": "DHS_" + children["hv021"].astype(int).astype(str),
            "age_months": children["hc1"].astype(float).round(2),
            "age_years": (children["hc1"].astype(float) / 12.0).round(3),
            "sex": children["hv104"].map({1: "MALE", 2: "FEMALE"}),
            "region": "DHS_Region_" + children["hv024"].astype(int).astype(str),
            "urban_rural": children["hv025"].map({1: "Urban", 2: "Rural"}),
            "dietary_diversity": _dhs_child_dietary_diversity(children),
            "wealth_quintile": children["hv270"].astype(float),
            "household_size": children["hv009"].astype(float),
            "food_security_tier": np.nan,
            "improved_water": _dhs_improved_water(children["hv201"]),
            "improved_sanitation": _dhs_improved_sanitation(children["hv205"]),
            "activity_level": np.nan,
            "muac_cm": np.nan,
            "muac_age_ratio": np.nan,
            "bmi": child_bmi.round(3),
        }
    )

    # 2) DHS Women 15-49 years (ha40 = BMI * 100)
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
    women_df = pd.DataFrame(
        {
            "record_id": "DHS_W_" + women["hv001"].astype(int).astype(str) + "_" + women["hv002"].astype(int).astype(str) + "_" + women["hvidx"].astype(int).astype(str),
            "dataset_source": "DHS_ZZ62_WOMAN",
            "cluster_num": women["hv021"].astype(int),
            "cluster_id": "DHS_" + women["hv021"].astype(int).astype(str),
            "age_months": women_age_m.round(2),
            "age_years": (women_age_m / 12.0).round(3),
            "sex": "FEMALE",
            "region": "DHS_Region_" + women["hv024"].astype(int).astype(str),
            "urban_rural": women["hv025"].map({1: "Urban", 2: "Rural"}),
            "dietary_diversity": np.nan,
            "wealth_quintile": women["hv270"].astype(float),
            "household_size": women["hv009"].astype(float),
            "food_security_tier": np.nan,
            "improved_water": _dhs_improved_water(women["hv201"]),
            "improved_sanitation": _dhs_improved_sanitation(women["hv205"]),
            "activity_level": np.nan,
            "muac_cm": np.nan,
            "muac_age_ratio": np.nan,
            "bmi": women_bmi.round(3),
        }
    )

    dhs = pd.concat([children_df, women_df], ignore_index=True)
    dhs = dhs[(dhs["bmi"] >= 8.0) & (dhs["bmi"] <= 70.0)].reset_index(drop=True)

    # 80/20 PSU cluster split via GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, holdout_idx = next(gss.split(dhs, groups=dhs["cluster_num"]))
    dhs["split_tag"] = SPLIT_TRAIN_DHS
    dhs.loc[holdout_idx, "split_tag"] = SPLIT_HOLDOUT_DHS_CLUSTER
    dhs = dhs.drop(columns=["cluster_num"])
    return dhs


def build_unified_dataset() -> pd.DataFrame:
    lms_tables = load_who_lms()

    nhanes_15_16 = _load_nhanes_cycle(
        "DEMO_I.xpt", "BMX_I.xpt", "DR1TOT_I.xpt", "FSQ_I.xpt", "PAQ_I.xpt",
        SPLIT_TRAIN_NHANES_15_16, "NHANES_2015_2016",
    )
    nhanes_17_20 = _load_nhanes_cycle(
        "P_DEMO.xpt", "P_BMX.xpt", "P_DR1TOT.xpt", "P_FSQ.xpt", "P_PAQ.xpt",
        SPLIT_TRAIN_NHANES_17_20, "NHANES_2017_2020",
    )
    nhanes_21_23 = _load_nhanes_cycle(
        "DEMO_L.xpt", "BMX_L.xpt", "DR1TOT_L.xpt", "FSQ_L.xpt", "PAQ_L.xpt",
        SPLIT_HOLDOUT_NHANES_21_23, "NHANES_2021_2023",
    )
    dhs = _load_dhs()

    unified = pd.concat([nhanes_15_16, nhanes_17_20, nhanes_21_23, dhs], ignore_index=True)

    # Zero leakage guard: assert no height/weight columns survived
    leaked = FORBIDDEN_LEAKAGE_COLUMNS.intersection({c.lower() for c in unified.columns})
    if leaked:
        raise AssertionError(f"Leakage columns detected: {leaked}")

    # Deterministic WHO labeling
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
    return unified


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_unified_dataset()
    df.to_csv(UNIFIED_DATASET_PATH, index=False)

    print(f"Saved unified dataset to {UNIFIED_DATASET_PATH} with shape={df.shape}")
    print("Split breakdown:")
    print(df["split_tag"].value_counts().to_string())
    print("\nWHO status breakdown:")
    print(df["who_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
