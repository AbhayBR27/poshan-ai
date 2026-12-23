"""Run standardized K-Means (k=4) clustering and export subgroup-accurate community_patterns.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ARTIFACTS_DIR, COMMUNITY_PATTERNS_PATH, RANDOM_STATE, UNIFIED_DATASET_PATH


def _largest_remainder_percentages(counts: list[int]) -> list[int]:
    """Convert raw counts into integer percentages summing strictly to 100."""
    total = sum(counts)
    if total <= 0:
        return [0 for _ in counts]
    exact = [(c / total) * 100.0 for c in counts]
    floors = [int(np.floor(x)) for x in exact]
    remainder = 100 - sum(floors)
    order = sorted(range(len(counts)), key=lambda i: exact[i] - floors[i], reverse=True)
    for idx in order[:remainder]:
        floors[idx] += 1
    return floors


def _describe_cluster(stats: dict[str, Any], idx: int) -> tuple[str, str, str, str]:
    """Assign deterministic, non-diagnostic cluster title, description, focus, and risk_tier."""
    mean_age_yr = float(stats["mean_age_years"])
    mean_bmi = float(stats["mean_bmi"])
    mean_nz = float(stats["mean_nutrition_z"])
    mean_diet = float(stats["mean_diet_num"])
    mean_wealth = float(stats["mean_wealth"])

    if mean_age_yr < 10.0:
        title = "Young Children & Early Growth Window"
        desc = (
            "Early-childhood and school-entry cohort with growth-monitoring needs "
            "and varied household dietary diversity."
        )
        focus = "Priority follow-up screening"
        risk_tier = "NEEDS_ASSESSMENT" if mean_nz < -0.5 or mean_diet < 1.8 else "AT_RISK"
    elif mean_bmi >= 30.0 or mean_age_yr >= 45.0:
        title = "Elevated BMI / Obesity Risk – Older Adults"
        desc = (
            "Older adult cohort exhibiting elevated BMI and higher metabolic screening need."
        )
        focus = "Balanced diet & clinical follow-up"
        risk_tier = "AT_RISK"
    elif mean_bmi >= 25.0 or mean_nz >= 1.5:
        title = "Early Overweight Transition – Mixed Adults"
        desc = (
            "Mid-age mixed cohort with moderately elevated BMI and emerging overnutrition screening need."
        )
        focus = "Balanced diet & activity counseling"
        risk_tier = "AT_RISK"
    elif mean_diet < 1.8 or mean_wealth <= 2.2:
        title = "Low Dietary Diversity & Lower Wealth"
        desc = (
            "Households with constrained wealth quintiles and lower dietary variety across mixed regions."
        )
        focus = "Local nutrition workshops & support"
        risk_tier = "AT_RISK"
    elif mean_nz >= -0.5:
        title = "Balanced Intake – Healthy Reference"
        desc = (
            "Cohort maintaining balanced dietary variety and anthropometric z-scores within expected WHO bounds."
        )
        focus = "Maintain current outreach"
        risk_tier = "NORMAL"
    else:
        title = f"Moderate Nutrition Profile – Group {idx + 1}"
        desc = "Mixed-age community cohort with moderate dietary diversity and routine monitoring needs."
        focus = "Routine community growth checks"
        risk_tier = "NORMAL"

    return title, desc, focus, risk_tier


def build_community_patterns() -> dict[str, Any]:
    df = pd.read_csv(UNIFIED_DATASET_PATH, low_memory=False)

    diet_map = {"Low": 1.0, "Medium": 2.0, "High": 3.0}
    age_months = pd.to_numeric(df["age_months"], errors="coerce")
    bmi = pd.to_numeric(df["bmi"], errors="coerce")
    who_zscore = pd.to_numeric(df["who_zscore"], errors="coerce")
    nutrition_z = np.where(age_months <= 228.0, who_zscore, (bmi - 21.75) / 3.25)

    work = pd.DataFrame(
        {
            "nutrition_z": nutrition_z,
            "diet_num": df["dietary_diversity"].map(diet_map),
            "wealth_quintile": pd.to_numeric(df["wealth_quintile"], errors="coerce"),
            "age_months": age_months,
            "who_zscore": who_zscore,
            "bmi": bmi,
        }
    )

    # Cluster strictly on nutrition + socioeconomic + age phenotype (no survey/WASH source confounders)
    cluster_cols = ["nutrition_z", "diet_num", "wealth_quintile", "age_months"]
    pre_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_scaled = pre_pipe.fit_transform(work[cluster_cols])
    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    labels = kmeans.fit_predict(X_scaled)
    sil_score = float(
        silhouette_score(
            X_scaled,
            labels,
            sample_size=min(5000, len(X_scaled)),
            random_state=RANDOM_STATE,
        )
    )

    df["cluster_id"] = labels
    work["cluster_id"] = labels
    work["age_years"] = pd.to_numeric(df["age_years"], errors="coerce")

    filter_masks = {
        "all": pd.Series(True, index=df.index),
        "rural": df["urban_rural"] == "Rural",
        "urban": df["urban_rural"] == "Urban",
        "under5": df["age_months"] < 60.0,
    }
    filter_totals = {f: int(m.sum()) for f, m in filter_masks.items()}

    raw_counts: dict[str, list[int]] = {f: [] for f in filter_masks}
    cluster_ids = [0, 1, 2, 3]
    for f, mask in filter_masks.items():
        sub = df.loc[mask, "cluster_id"]
        for cid in cluster_ids:
            raw_counts[f].append(int((sub == cid).sum()))

    shares_by_filter = {f: _largest_remainder_percentages(raw_counts[f]) for f in filter_masks}

    clusters_out: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for i, cid in enumerate(cluster_ids):
        sub_df = df[df["cluster_id"] == cid]
        sub_w = work[work["cluster_id"] == cid]
        who_z_coverage = float(sub_w["who_zscore"].notna().mean()) if len(sub_w) > 0 else 0.0
        mean_who_z = round(float(sub_w["who_zscore"].mean()), 3) if who_z_coverage >= 0.20 else None
        stats = {
            "mean_age_years": round(float(sub_w["age_years"].mean()), 2),
            "mean_bmi": round(float(sub_w["bmi"].mean()), 2),
            "mean_who_zscore": mean_who_z,
            "mean_nutrition_z": round(float(sub_w["nutrition_z"].mean()), 3),
            "mean_diet_num": float(sub_w["diet_num"].mean()) if sub_w["diet_num"].notna().any() else 2.0,
            "mean_wealth": float(sub_w["wealth_quintile"].mean()) if sub_w["wealth_quintile"].notna().any() else 3.0,
        }
        title, desc, focus, risk_tier = _describe_cluster(stats, i)
        if title in seen_titles:
            title = f"{title} (Group {cid + 1})"
        seen_titles.add(title)

        # Real descriptive shares computed directly from the clustered dataset
        diet_series = sub_df["dietary_diversity"].dropna()
        diet_counts = [
            int((diet_series == "Low").sum()),
            int((diet_series == "Medium").sum()),
            int((diet_series == "High").sum()),
        ]
        diet_pct_vals = _largest_remainder_percentages(diet_counts)
        dietary_diversity_pct = {
            "Low": diet_pct_vals[0],
            "Medium": diet_pct_vals[1],
            "High": diet_pct_vals[2],
        }

        status_series = sub_df["who_status"].dropna() if "who_status" in sub_df.columns else pd.Series([], dtype=object)
        bmi_risk_pct = (
            round(float((status_series != "Normal").mean() * 100.0), 1)
            if len(status_series) > 0
            else None
        )

        if risk_tier == "NORMAL":
            action_category = "Maintain Outreach"
        elif stats["mean_bmi"] >= 30.0 or risk_tier == "NEEDS_ASSESSMENT":
            action_category = "Further Assessment"
        else:
            action_category = "Nutrition Education"

        cluster_shares = {f: shares_by_filter[f][i] for f in filter_masks}
        cluster_counts = {f: raw_counts[f][i] for f in filter_masks}
        tags = ["all"] + [f for f in ("rural", "urban", "under5") if cluster_shares[f] > 0]

        clusters_out.append(
            {
                "cluster_id": cid,
                "title": title,
                "description": desc,
                "focus": focus,
                "risk_tier": risk_tier,
                "action_category": action_category,
                "tags": tags,
                "shares": cluster_shares,
                "counts": cluster_counts,
                "dietary_diversity_pct": dietary_diversity_pct,
                "bmi_risk_pct": bmi_risk_pct,
                "centroid_summary": {
                    "mean_age_years": stats["mean_age_years"],
                    "mean_bmi": stats["mean_bmi"],
                    "mean_who_zscore": stats["mean_who_zscore"],
                    "mean_nutrition_z": stats["mean_nutrition_z"],
                },
            }
        )

    clusters_out.sort(key=lambda c: c["shares"]["all"], reverse=True)

    return {
        "schema_version": "1.1",
        "k": 4,
        "silhouette_score": round(sil_score, 4),
        "total_records": int(len(df)),
        "filters": ["all", "rural", "urban", "under5"],
        "filter_totals": filter_totals,
        "clusters": clusters_out,
        "footnote": "Group-level patterns only — not for individual diagnosis.",
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_community_patterns()
    with open(COMMUNITY_PATTERNS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"Saved community patterns to {COMMUNITY_PATTERNS_PATH} "
        f"(total={payload['total_records']}, silhouette={payload['silhouette_score']})"
    )
    for flt in payload["filters"]:
        total_pct = sum(c["shares"][flt] for c in payload["clusters"])
        print(f"  Filter '{flt}' (n={payload['filter_totals'][flt]}): share sum = {total_pct}%")


if __name__ == "__main__":
    main()
