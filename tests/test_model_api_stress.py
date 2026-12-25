"""Standalone black-box Model-via-API Stress Test & Robustness Audit for the compiled Rust server.

Launches server/target/release/poshanai-server.exe on an isolated port with POSHAN_API_KEY_SHA256
and executes 100% of model evaluations, robustness, boundary, monotonicity, fairness, and OOD tests
over live HTTP (POST /assess with X-API-Key). Zero Python ML model imports are used.
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_BIN = REPO_ROOT / "server" / "target" / "release" / (
    "poshanai-server.exe" if os.name == "nt" else "poshanai-server"
)
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DATASET_CSV = ARTIFACTS_DIR / "unified_nutrition_dataset.csv"

API_SECRET = "stress-audit-poshan-key-2026"
API_KEY_HASH = hashlib.sha256(API_SECRET.encode("utf-8")).hexdigest()
WHO_CLASSES = ["Underweight", "Normal", "Overweight", "Obese"]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_rust_server(port: int) -> tuple[subprocess.Popen, Path, Path]:
    if not SERVER_BIN.exists():
        raise FileNotFoundError(f"Release binary not found at {SERVER_BIN}. Build with `cargo build --release`.")
    env = os.environ.copy()
    env["PORT"] = str(port)
    env["POSHAN_ARTIFACTS_DIR"] = str(ARTIFACTS_DIR)
    env["POSHAN_API_KEY_SHA256"] = API_KEY_HASH

    tmp_dir = Path(tempfile.mkdtemp(prefix="poshan_stress_"))
    out_path = tmp_dir / "stdout.log"
    err_path = tmp_dir / "stderr.log"
    out_f = open(out_path, "w", encoding="utf-8")
    err_f = open(err_path, "w", encoding="utf-8")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(
        [str(SERVER_BIN)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=out_f,
        stderr=err_f,
        text=True,
        creationflags=flags,
    )
    proc._log_files = (out_f, err_f)  # type: ignore[attr-defined]

    deadline = time.perf_counter() + 15.0
    with httpx.Client(timeout=1.0, trust_env=False) as client:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                out_f.close()
                err_f.close()
                raise RuntimeError(f"Server exited ({proc.returncode}): {err_path.read_text(encoding='utf-8')}")
            try:
                if client.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    return proc, out_path, err_path
            except Exception:
                time.sleep(0.02)
    proc.kill()
    out_f.close()
    err_f.close()
    raise TimeoutError("Rust server failed to respond on /health within 15s")


def _stop_rust_server(proc: subprocess.Popen, out_path: Path, err_path: Path) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    for f in getattr(proc, "_log_files", ()):
        try:
            f.close()
        except Exception:
            pass
    shutil.rmtree(out_path.parent, ignore_errors=True)


def assert_universal_invariants(body: dict[str, Any], expect_muac_override: bool | None = None) -> None:
    """Verify strict invariants on every HTTP 200 /assess response."""
    def _check_finite(obj: Any) -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj), f"Non-finite float in response: {obj}"
        elif isinstance(obj, list):
            for x in obj:
                _check_finite(x)
        elif isinstance(obj, dict):
            for v in obj.values():
                _check_finite(v)

    _check_finite(body)
    q10, q90 = body["bmi_interval_80pct"]
    pred = body["predicted_bmi"]
    assert q10 <= pred <= q90, f"Interval inversion: {q10} <= {pred} <= {q90}"

    probs = body["class_probabilities"]
    assert set(probs.keys()) == set(WHO_CLASSES), f"Bad class keys: {probs}"
    for p in probs.values():
        assert 0.0 <= p <= 1.0, f"Prob out of [0,1]: {p}"
    assert abs(sum(probs.values()) - 1.0) <= 1e-3, f"Prob sum != 1: {sum(probs.values())}"

    is_override = ("SAM" in body["reference_standard"]) or ("MAM" in body["reference_standard"])
    if expect_muac_override is True:
        assert is_override, f"Expected MUAC override, got {body['reference_standard']}"
    elif expect_muac_override is False:
        assert not is_override, f"Unexpected MUAC override: {body['reference_standard']}"

    if not is_override and body["source"] == "AI_MODEL":
        assert body["low_confidence_flag"] == (body["confidence"] < 0.55), (
            f"low_confidence_flag={body['low_confidence_flag']} vs confidence={body['confidence']}"
        )


def _compute_binary_auc_pr(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float | None, float | None]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return None, None
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = np.concatenate(([0.0], tp / n_pos))
    fpr = np.concatenate(([0.0], fp / n_neg))
    auroc = float(np.trapezoid(tpr, fpr))

    precisions = tp / (tp + fp)
    pr_auc = float(np.sum(precisions[y_sorted == 1]) / n_pos)
    return round(auroc, 4), round(pr_auc, 4)


def _compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
    probs_list: list[dict[str, float]],
) -> dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n
    recalls: dict[str, float] = {}
    f1s: list[float] = []
    for cls in WHO_CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls[cls] = round(rec, 4)
        if (tp + fn) > 0 or (tp + fp) > 0:
            f1s.append(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    # Multiclass top-label ECE
    confs = np.array([max(pr.values()) for pr in probs_list], dtype=float)
    top_cls = [max(pr, key=pr.get) for pr in probs_list]  # type: ignore[arg-type]
    correct = np.array([1.0 if tc == yt else 0.0 for tc, yt in zip(top_cls, y_true)], dtype=float)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confs[mask])))

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "underweight_recall": recalls["Underweight"],
        "recall_by_class": recalls,
        "ece": round(ece, 4),
    }


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, q10: np.ndarray, q90: np.ndarray) -> dict[str, Any]:
    if len(y_true) == 0:
        return {"n": 0}
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    cov = float(np.mean((y_true >= q10) & (y_true <= q90)))
    return {
        "n": int(len(y_true)),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "cqr_80pct_coverage": round(cov, 4),
    }


def _row_to_assess_payload(row: dict[str, str], include_muac: bool) -> dict[str, Any]:
    age_m = float(row["age_months"])
    age_y = float(row["age_years"])
    payload: dict[str, Any] = {
        "age": round(age_m, 2) if age_m <= 60.0 else round(age_y, 3),
        "age_unit": "MONTHS" if age_m <= 60.0 else "YEARS",
        "sex": row["sex"],
        "region": row["region"],
        "urban_rural": row["urban_rural"],
        "dietary_diversity": row["dietary_diversity"],
    }
    if row.get("wealth_quintile"):
        wq = int(float(row["wealth_quintile"]))
        if 1 <= wq <= 5:
            payload["wealth_quintile"] = wq
    if row.get("household_size"):
        hs = int(float(row["household_size"]))
        if 1 <= hs <= 50:
            payload["household_size"] = hs
    if row.get("food_security_tier") in ("High", "Marginal", "Low", "VeryLow"):
        payload["food_security_tier"] = row["food_security_tier"]
    if row.get("improved_water") in ("0.0", "1.0", "0", "1"):
        payload["improved_water"] = float(row["improved_water"]) == 1.0
    if row.get("improved_sanitation") in ("0.0", "1.0", "0", "1"):
        payload["improved_sanitation"] = float(row["improved_sanitation"]) == 1.0
    if row.get("activity_level") in ("Low", "Moderate", "High"):
        payload["activity_level"] = row["activity_level"]
    if row.get("diet_quality_rating"):
        payload["diet_rating"] = row["diet_quality_rating"]
    if row.get("ever_breastfed") in ("0.0", "1.0", "0", "1"):
        payload["ever_breastfed"] = float(row["ever_breastfed"]) == 1.0
    if row.get("food_groups_count"):
        payload["food_groups_count"] = float(row["food_groups_count"])
    if row.get("meals_out_per_week"):
        payload["meals_out_per_week"] = float(row["meals_out_per_week"])
    if row.get("illness_fever") in ("0.0", "1.0", "0", "1"):
        payload["recent_fever"] = float(row["illness_fever"]) == 1.0
    if row.get("illness_cough") in ("0.0", "1.0", "0", "1"):
        payload["recent_cough"] = float(row["illness_cough"]) == 1.0
    if row.get("illness_diarrhea") in ("0.0", "1.0", "0", "1"):
        payload["recent_diarrhea"] = float(row["illness_diarrhea"]) == 1.0

    if include_muac and row.get("muac_cm"):
        m = float(row["muac_cm"])
        if 8.0 <= m <= 45.0:
            payload["muac_cm"] = m
    return payload


def _load_stratified_holdouts() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rng = random.Random(42)
    buckets_t1: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    nhanes_muac_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)

    with open(DATASET_CSV, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sp = row["split_tag"]
            if sp not in ("holdout_temporal_nhanes_2021_2023", "holdout_cluster_dhs", "holdout_cluster_ihds"):
                continue
            if row["dietary_diversity"] not in ("Low", "Medium", "High"):
                continue
            am = float(row["age_months"])
            band = "under5" if am <= 60.0 else ("youth" if am <= 228.0 else "adult")
            buckets_t1[(sp, band, row["urban_rural"])].append(row)
            if sp == "holdout_temporal_nhanes_2021_2023" and row.get("muac_cm"):
                m = float(row["muac_cm"])
                if 8.0 <= m <= 45.0 and not (am < 60.0 and m > 26.0) and not (am >= 240.0 and m < 14.0):
                    nhanes_muac_buckets[band].append(row)

    # Proportionally stratified across (split, age_band, urban_rural) preserving natural WHO class priors
    t1_sample: list[dict[str, str]] = []
    for (sp, band, ur), items in sorted(buckets_t1.items()):
        rng.shuffle(items)
        if sp == "holdout_cluster_dhs":
            t1_sample.extend(items)  # all 210 eligible DHS unseen PSU records
        elif sp == "holdout_temporal_nhanes_2021_2023":
            t1_sample.extend(items[:200])
        else:
            # IHDS 20% unseen PSU
            t1_sample.extend(items[:100])

    t2_sample: list[dict[str, str]] = []
    for band, items in sorted(nhanes_muac_buckets.items()):
        rng.shuffle(items)
        t2_sample.extend(items[:280])

    return t1_sample, t2_sample


async def suite1_and_suite5_live_holdout(base: str) -> tuple[dict[str, Any], dict[str, Any]]:
    t1_rows, t2_rows = _load_stratified_holdouts()
    headers = {"X-API-Key": API_SECRET}
    limits = httpx.Limits(max_connections=80, max_keepalive_connections=80)

    async def eval_rows(rows: list[dict[str, str]], include_muac: bool) -> list[tuple[dict[str, str], dict[str, Any]]]:
        sem = asyncio.Semaphore(50)
        out: list[tuple[dict[str, str], dict[str, Any]]] = []
        async with httpx.AsyncClient(base_url=base, headers=headers, limits=limits, timeout=15.0, trust_env=False) as client:
            async def one(r: dict[str, str]) -> tuple[dict[str, str], dict[str, Any]]:
                payload = _row_to_assess_payload(r, include_muac=include_muac)
                async with sem:
                    resp = await client.post("/assess", json=payload)
                assert resp.status_code == 200, f"Holdout HTTP {resp.status_code}: {resp.text} | payload={payload}"
                body = resp.json()
                assert_universal_invariants(body)
                return r, body

            out = await asyncio.gather(*(one(r) for r in rows))
        return out

    t1_pairs = await eval_rows(t1_rows, include_muac=False)
    t2_pairs = await eval_rows(t2_rows, include_muac=True)

    def summarize_pairs(pairs: list[tuple[dict[str, str], dict[str, Any]]]) -> dict[str, Any]:
        y_true_bmi = np.array([float(r["bmi"]) for r, _ in pairs], dtype=float)
        y_pred_bmi = np.array([float(b["predicted_bmi"]) for _, b in pairs], dtype=float)
        q10 = np.array([float(b["bmi_interval_80pct"][0]) for _, b in pairs], dtype=float)
        q90 = np.array([float(b["bmi_interval_80pct"][1]) for _, b in pairs], dtype=float)
        y_true_cls = [r["who_status"] for r, _ in pairs]
        y_pred_cls = [b["who_status"] for _, b in pairs]
        probs = [b["class_probabilities"] for _, b in pairs]

        reg = _compute_regression_metrics(y_true_bmi, y_pred_bmi, q10, q90)
        cls = _compute_classification_metrics(y_true_cls, y_pred_cls, probs)
        return {**reg, **cls}

    # Auxiliary head evaluation from live /assess responses
    stunt_pairs = [(int(float(r["stunted"])), b["stunting_risk"]) for r, b in t1_pairs if r.get("stunted") and b.get("stunting_risk") is not None]
    waste_pairs = [(int(float(r["wasting"])), b["wasting_risk"]) for r, b in t1_pairs if r.get("wasting") and b.get("wasting_risk") is not None]
    anaem_nh_pairs = [(int(float(r["anaemia_flag"])), b["anaemia_risk"]) for r, b in t1_pairs if r["split_tag"] == "holdout_temporal_nhanes_2021_2023" and r.get("anaemia_flag") and b.get("anaemia_risk") is not None]
    anaem_dhs_pairs = [(int(float(r["anaemia_flag"])), b["anaemia_risk"]) for r, b in t1_pairs if r["split_tag"] == "holdout_cluster_dhs" and r.get("anaemia_flag") and b.get("anaemia_risk") is not None]

    stunt_auroc, stunt_pr = _compute_binary_auc_pr(np.array([x[0] for x in stunt_pairs]), np.array([x[1] for x in stunt_pairs]))
    waste_auroc, waste_pr = _compute_binary_auc_pr(np.array([x[0] for x in waste_pairs]), np.array([x[1] for x in waste_pairs]))
    ana_nh_auroc, ana_nh_pr = _compute_binary_auc_pr(np.array([x[0] for x in anaem_nh_pairs]), np.array([x[1] for x in anaem_nh_pairs]))
    ana_dhs_auroc, ana_dhs_pr = _compute_binary_auc_pr(np.array([x[0] for x in anaem_dhs_pairs]), np.array([x[1] for x in anaem_dhs_pairs]))

    # 25 brand-new synthetic/out-of-sample field personas
    personas = [
        {"age": 8, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Bihar", "dietary_diversity": "Low", "improved_water": False, "improved_sanitation": False, "recent_diarrhea": True, "wealth_quintile": 1},
        {"age": 14, "age_unit": "MONTHS", "sex": "MALE", "region": "Odisha", "dietary_diversity": "Low", "muac_cm": 11.1, "improved_water": False, "wealth_quintile": 1},
        {"age": 22, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Rajasthan", "dietary_diversity": "Medium", "muac_cm": 12.1, "recent_fever": True, "wealth_quintile": 2},
        {"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "High", "muac_cm": 15.8, "improved_water": True, "improved_sanitation": True},
        {"age": 48, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Jharkhand", "dietary_diversity": "Low", "household_size": 8, "wealth_quintile": 1, "recent_cough": True},
        {"age": 7, "age_unit": "YEARS", "sex": "MALE", "region": "Uttar Pradesh", "dietary_diversity": "Low", "wealth_quintile": 2, "improved_sanitation": False},
        {"age": 12, "age_unit": "YEARS", "sex": "FEMALE", "region": "Mumbai Urban", "dietary_diversity": "High", "activity_level": "Low", "muac_cm": 24.5},
        {"age": 15, "age_unit": "YEARS", "sex": "MALE", "region": "Delhi", "dietary_diversity": "Medium", "activity_level": "High", "muac_cm": 25.0},
        {"age": 17, "age_unit": "YEARS", "sex": "FEMALE", "region": "Kerala", "dietary_diversity": "High", "wealth_quintile": 5, "muac_cm": 28.5},
        {"age": 18, "age_unit": "YEARS", "sex": "MALE", "region": "Remote Rural Hamlet", "dietary_diversity": "Low", "muac_cm": 19.5},
        {"age": 25, "age_unit": "YEARS", "sex": "FEMALE", "region": "Tamil Nadu", "dietary_diversity": "Medium", "muac_cm": 26.0, "activity_level": "Moderate"},
        {"age": 32, "age_unit": "YEARS", "sex": "MALE", "region": "Bengaluru Metro", "dietary_diversity": "High", "muac_cm": 33.5, "activity_level": "Low"},
        {"age": 40, "age_unit": "YEARS", "sex": "FEMALE", "region": "Maharashtra", "dietary_diversity": "Low", "food_security_tier": "VeryLow", "wealth_quintile": 1},
        {"age": 52, "age_unit": "YEARS", "sex": "MALE", "region": "Punjab", "dietary_diversity": "High", "muac_cm": 35.0, "wealth_quintile": 5},
        {"age": 68, "age_unit": "YEARS", "sex": "FEMALE", "region": "West Bengal", "dietary_diversity": "Medium", "muac_cm": 22.0, "wealth_quintile": 2},
        {"age": 85, "age_unit": "YEARS", "sex": "MALE", "region": "Tamil Nadu", "dietary_diversity": "Medium", "activity_level": "Low", "muac_cm": 23.0},
        {"age": 85, "age_unit": "YEARS", "sex": "FEMALE", "region": "Delhi", "dietary_diversity": "High", "activity_level": "Low", "muac_cm": 29.0},
        {"age": 30, "age_unit": "MONTHS", "sex": "MALE", "region": "Madhya Pradesh", "dietary_diversity": "Low", "muac_cm": 12.6, "wealth_quintile": 1},
        {"age": 18, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Assam", "dietary_diversity": "Medium", "weight_kg": 7.8, "height_cm": 76.0, "head_circumference_cm": 44.5},
        {"age": 42, "age_unit": "MONTHS", "sex": "MALE", "region": "Gujarat", "dietary_diversity": "High", "weight_kg": 15.2, "height_cm": 99.0},
        {"age": 14, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "Medium", "weight_kg": 46.0, "height_cm": 156.0},
        {"age": 29, "age_unit": "YEARS", "sex": "MALE", "region": "Karnataka", "dietary_diversity": "High", "weight_kg": 88.0, "height_cm": 172.0},
        {"age": 62, "age_unit": "YEARS", "sex": "FEMALE", "region": "Andhra Pradesh", "dietary_diversity": "Low", "food_security_tier": "Low"},
        {"age": 9, "age_unit": "MONTHS", "sex": "MALE", "region": "Chhattisgarh", "dietary_diversity": "Low", "ever_breastfed": True, "muac_cm": 13.0},
        {"age": 45, "age_unit": "YEARS", "sex": "FEMALE", "region": "Zanskar Valley", "dietary_diversity": "Medium", "muac_cm": 24.5},
    ]
    assert len(personas) == 25
    persona_results = []
    with httpx.Client(base_url=base, headers=headers, timeout=10.0, trust_env=False) as client:
        for idx, p in enumerate(personas):
            r = client.post("/assess", json=p)
            assert r.status_code == 200, f"Persona {idx} failed: {r.status_code} {r.text}"
            b = r.json()
            assert_universal_invariants(b)
            assert 10.0 <= b["predicted_bmi"] <= 50.0, f"Implausible persona BMI {b['predicted_bmi']}"
            persona_results.append({"id": idx + 1, "track": b["model_track"], "bmi": b["predicted_bmi"], "status": b["who_status"], "tier": b["risk_tier"]})

    # Suite 1 summary
    t1_by_split = {}
    for sp_name, sp_tag in [("nhanes_2021_2023", "holdout_temporal_nhanes_2021_2023"), ("dhs_20pct_psu", "holdout_cluster_dhs"), ("ihds_20pct_psu", "holdout_cluster_ihds")]:
        sub = [(r, b) for r, b in t1_pairs if r["split_tag"] == sp_tag]
        if sub:
            t1_by_split[sp_name] = summarize_pairs(sub)

    suite1 = {
        "status": "PASS",
        "track1_overall": summarize_pairs(t1_pairs),
        "track1_by_split": t1_by_split,
        "track2_nhanes_2021_2023": summarize_pairs(t2_pairs),
        "auxiliary_live": {
            "stunting_0_60m": {"n": len(stunt_pairs), "auroc": stunt_auroc, "pr_auc": stunt_pr},
            "wasting_0_60m": {"n": len(waste_pairs), "auroc": waste_auroc, "pr_auc": waste_pr},
            "anaemia_nhanes_cbc_l": {"n": len(anaem_nh_pairs), "auroc": ana_nh_auroc, "pr_auc": ana_nh_pr},
            "anaemia_dhs_psu": {"n": len(anaem_dhs_pairs), "auroc": ana_dhs_auroc, "pr_auc": ana_dhs_pr},
        },
        "personas_checked": len(persona_results),
        "personas_sample": persona_results[:5],
    }

    # Suite 5: Subgroup fairness & blind-spot audit
    def subgroup_slice(pairs: list[tuple[dict[str, str], dict[str, Any]]]) -> dict[str, Any]:
        slices = {
            "MALE": [(r, b) for r, b in pairs if r["sex"] == "MALE"],
            "FEMALE": [(r, b) for r, b in pairs if r["sex"] == "FEMALE"],
            "0-5y": [(r, b) for r, b in pairs if float(r["age_months"]) <= 60.0],
            "5-19y": [(r, b) for r, b in pairs if 60.0 < float(r["age_months"]) <= 228.0],
            "20-59y": [(r, b) for r, b in pairs if 228.0 < float(r["age_months"]) < 720.0],
            "60+y": [(r, b) for r, b in pairs if float(r["age_months"]) >= 720.0],
            "Rural": [(r, b) for r, b in pairs if r["urban_rural"] == "Rural"],
            "Urban": [(r, b) for r, b in pairs if r["urban_rural"] == "Urban"],
        }
        out_slices = {}
        flags = []
        for sname, spairs in slices.items():
            if not spairs:
                out_slices[sname] = {"n": 0}
                continue
            sm = summarize_pairs(spairs)
            out_slices[sname] = {
                "n": sm["n"],
                "mae": sm["mae"],
                "cqr_80pct_coverage": sm["cqr_80pct_coverage"],
                "macro_f1": sm["macro_f1"],
                "underweight_recall": sm["underweight_recall"],
            }
            if sm["cqr_80pct_coverage"] < 0.70:
                flags.append(f"{sname}: coverage={sm['cqr_80pct_coverage']} < 0.70")
            uw_n = sum(1 for r, _ in spairs if r["who_status"] == "Underweight")
            if uw_n >= 10 and sm["underweight_recall"] < 0.10:
                flags.append(f"{sname}: underweight_recall={sm['underweight_recall']} (n_uw={uw_n})")
        return {"slices": out_slices, "flags": flags}

    suite5 = {
        "status": "PASS",
        "track1_subgroups": subgroup_slice(t1_pairs),
        "track2_subgroups": subgroup_slice(t2_pairs),
    }
    return suite1, suite5


def suite2_unknown_and_messy(base: str) -> dict[str, Any]:
    headers = {"X-API-Key": API_SECRET}
    with httpx.Client(base_url=base, headers=headers, timeout=10.0, trust_env=False) as client:
        dirty_regions = [
            "Zanskar Valley", "Remote Tribal Hamlet 99", "Bengaluru Metro",
            "Tier-3 Peri-Urban Block", "rUrAl", "कर्नाटक ग्रामीण",
            "Block #42 / Sector-B (North)", "123456", "   Rural-Zone   ",
        ]
        dirty_bmis = []
        for reg in dirty_regions:
            r = client.post("/assess", json={"age": 28, "age_unit": "YEARS", "sex": "FEMALE", "region": reg, "dietary_diversity": "Medium"})
            assert r.status_code == 200, f"Dirty region {reg!r} failed: {r.status_code}"
            b = r.json()
            assert_universal_invariants(b)
            assert 12.0 <= b["predicted_bmi"] <= 40.0, f"Wild BMI {b['predicted_bmi']} for {reg!r}"
            dirty_bmis.append(b["predicted_bmi"])

        # Determinism on unseen region
        r2 = client.post("/assess", json={"age": 28, "age_unit": "YEARS", "sex": "FEMALE", "region": "Zanskar Valley", "dietary_diversity": "Medium"}).json()
        assert r2["predicted_bmi"] == dirty_bmis[0]

        # Progressive missingness / ablation
        full_p = {
            "age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Sundarpur Block",
            "dietary_diversity": "Medium", "wealth_quintile": 3, "household_size": 4,
            "food_security_tier": "High", "improved_water": True, "improved_sanitation": True,
            "activity_level": "Moderate", "muac_cm": 28.0,
        }
        base_min = {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}
        r_min = client.post("/assess", json=base_min)
        assert r_min.status_code == 200
        assert_universal_invariants(r_min.json())
        r_full = client.post("/assess", json=full_p)
        assert r_full.status_code == 200
        assert_universal_invariants(r_full.json())

        ablation_bmis = {}
        for drop_k in ("wealth_quintile", "household_size", "food_security_tier", "improved_water", "improved_sanitation", "activity_level", "muac_cm"):
            sub_p = {k: v for k, v in full_p.items() if k != drop_k}
            res = client.post("/assess", json=sub_p)
            assert res.status_code == 200
            body = res.json()
            assert_universal_invariants(body)
            ablation_bmis[drop_k] = body["predicted_bmi"]

        # Contradictory profiles
        contradictions = [
            {"age": 34, "age_unit": "YEARS", "sex": "FEMALE", "region": "Delhi", "dietary_diversity": "Low", "wealth_quintile": 5, "food_security_tier": "VeryLow"},
            {"age": 25, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "High", "improved_water": False, "improved_sanitation": False},
            {"age": 18, "age_unit": "MONTHS", "sex": "MALE", "region": "Rural Block", "dietary_diversity": "Low", "activity_level": "High"},
        ]
        for cp in contradictions:
            res = client.post("/assess", json=cp)
            assert res.status_code == 200
            body = res.json()
            assert_universal_invariants(body)
            assert 10.0 <= body["predicted_bmi"] <= 45.0

    return {"status": "PASS", "dirty_regions_tested": len(dirty_regions), "dirty_bmi_range": [min(dirty_bmis), max(dirty_bmis)], "ablation_bmis": ablation_bmis}


def suite3_clinical_and_boundaries(base: str) -> dict[str, Any]:
    headers = {"X-API-Key": API_SECRET}
    with httpx.Client(base_url=base, headers=headers, timeout=10.0, trust_env=False) as client:
        # 3.1 Acute malnutrition override resilience (healthy confounders)
        for m, tag in [(8.0, "SAM"), (10.5, "SAM"), (11.49, "SAM"), (11.5, "MAM"), (12.49, "MAM")]:
            res = client.post("/assess", json={
                "age": 24, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Urban",
                "dietary_diversity": "High", "wealth_quintile": 5, "muac_cm": m
            })
            assert res.status_code == 200
            b = res.json()
            assert_universal_invariants(b, expect_muac_override=True)
            assert b["who_status"] == "Underweight" and b["risk_tier"] == "NEEDS_ASSESSMENT" and b["confidence"] == 1.0
            assert tag in b["reference_standard"]

        for non_ov_payload in [
            {"age": 24, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "High", "wealth_quintile": 5, "muac_cm": 12.5},
            {"age": 5, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "High", "wealth_quintile": 5, "muac_cm": 11.0},
            {"age": 60, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "High", "wealth_quintile": 5, "muac_cm": 11.0},
        ]:
            res = client.post("/assess", json=non_ov_payload)
            assert res.status_code == 200
            assert_universal_invariants(res.json(), expect_muac_override=False)

        # 3.2 Age-band seam continuity & z-score boundary
        seams = [
            (("5m", {"age": 5, "age_unit": "MONTHS"}), ("6m", {"age": 6, "age_unit": "MONTHS"})),
            (("24m", {"age": 24, "age_unit": "MONTHS"}), ("25m", {"age": 25, "age_unit": "MONTHS"})),
            (("59m", {"age": 59, "age_unit": "MONTHS"}), ("60m", {"age": 60, "age_unit": "MONTHS"})),
            (("60m", {"age": 60, "age_unit": "MONTHS"}), ("61m(5.08y)", {"age": 61 / 12.0, "age_unit": "YEARS"})),
            (("228m(19y)", {"age": 19, "age_unit": "YEARS"}), ("229m(19.083y)", {"age": 229 / 12.0, "age_unit": "YEARS"})),
        ]
        seam_jumps = {}
        for (l1, a1), (l2, a2) in seams:
            b1 = client.post("/assess", json={**a1, "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}).json()
            b2 = client.post("/assess", json={**a2, "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}).json()
            assert_universal_invariants(b1)
            assert_universal_invariants(b2)
            jump = round(abs(b2["predicted_bmi"] - b1["predicted_bmi"]), 2)
            seam_jumps[f"{l1}->{l2}"] = {"bmi_pair": [b1["predicted_bmi"], b2["predicted_bmi"]], "abs_jump": jump}
            assert jump < 5.0, f"Severe cliff jump at {l1}->{l2}: {jump}"
            if l1 == "228m(19y)":
                assert b1["who_zscore"] is not None and b2["who_zscore"] is None

        # 3.3 Extreme valid physiological corners
        corners = [
            {"age": 0, "age_unit": "MONTHS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Low", "household_size": 1},
            {"age": 100, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "High", "household_size": 50},
            {"age": 24, "age_unit": "MONTHS", "sex": "MALE", "region": "Rural", "dietary_diversity": "Low", "muac_cm": 8.0},
            {"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Rural", "dietary_diversity": "High", "muac_cm": 26.0},
            {"age": 30, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Low", "muac_cm": 14.0},
            {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "High", "muac_cm": 45.0},
            {"age": 25, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "weight_kg": 300.0, "height_cm": 250.0},
            {"age": 0, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Rural", "dietary_diversity": "Low", "weight_kg": 0.5, "height_cm": 30.0, "head_circumference_cm": 20.0},
        ]
        for c in corners:
            r = client.post("/assess", json=c)
            assert r.status_code == 200, f"Corner failed: {c} -> {r.status_code} {r.text}"
            assert_universal_invariants(r.json())

    return {"status": "PASS", "seam_jumps": seam_jumps, "corners_passed": len(corners)}


async def suite4_metamorphic_and_determinism(base: str) -> dict[str, Any]:
    headers = {"X-API-Key": API_SECRET}
    profiles = []
    for i in range(6):
        profiles.append((
            {"age": 12 + i * 8, "age_unit": "MONTHS", "sex": "FEMALE" if i % 2 == 0 else "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"},
            np.arange(13.0, 22.5, 0.5),
        ))
    for i in range(7):
        profiles.append((
            {"age": 7 + i * 2, "age_unit": "YEARS", "sex": "MALE" if i % 2 == 0 else "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High" if i % 2 else "Low"},
            np.arange(16.0, 32.5, 0.5),
        ))
    for i in range(7):
        profiles.append((
            {"age": 22 + i * 9, "age_unit": "YEARS", "sex": "FEMALE" if i % 2 == 0 else "MALE", "region": "Bihar" if i % 2 else "Urban", "dietary_diversity": "Medium"},
            np.arange(18.0, 42.5, 0.5),
        ))
    assert len(profiles) == 20

    t1_widths: list[float] = []
    t2_widths: list[float] = []
    mono_violations = 0
    sweep_points = 0

    with httpx.Client(base_url=base, headers=headers, timeout=10.0, trust_env=False) as client:
        for base_p, muac_grid in profiles:
            r1 = client.post("/assess", json=base_p).json()
            assert_universal_invariants(r1)
            t1_widths.append(r1["bmi_interval_80pct"][1] - r1["bmi_interval_80pct"][0])

            prev_bmi = -1.0
            mid_muac = float(muac_grid[len(muac_grid) // 2])
            for m in muac_grid:
                r2 = client.post("/assess", json={**base_p, "muac_cm": float(m)}).json()
                assert_universal_invariants(r2)
                sweep_points += 1
                if r2["predicted_bmi"] + 1e-4 < prev_bmi:
                    mono_violations += 1
                prev_bmi = r2["predicted_bmi"]
                if abs(float(m) - mid_muac) < 1e-6:
                    t2_widths.append(r2["bmi_interval_80pct"][1] - r2["bmi_interval_80pct"][0])

    assert mono_violations == 0, f"Detected {mono_violations} MUAC monotonicity violations!"
    mean_t1_w = float(np.mean(t1_widths))
    mean_t2_w = float(np.mean(t2_widths))
    assert mean_t2_w < mean_t1_w, f"Track 2 interval width {mean_t2_w} not narrower than Track 1 {mean_t1_w}"

    # Determinism: 20 identical concurrent requests
    det_payload = {"age": 34, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High", "muac_cm": 29.5}
    async with httpx.AsyncClient(base_url=base, headers=headers, timeout=10.0, trust_env=False) as aclient:
        resps = await asyncio.gather(*(aclient.post("/assess", json=det_payload) for _ in range(20)))
    raw_bodies = [r.text for r in resps]
    assert all(r.status_code == 200 for r in resps)
    assert len(set(raw_bodies)) == 1, "Non-deterministic responses across concurrent identical requests!"

    return {
        "status": "PASS",
        "profiles_swept": len(profiles),
        "sweep_points": sweep_points,
        "mono_violations": mono_violations,
        "mean_t1_interval_width": round(mean_t1_w, 3),
        "mean_t2_interval_width": round(mean_t2_w, 3),
        "concurrent_determinism_20x": True,
    }


def suite6_ood_422(base: str) -> dict[str, Any]:
    headers = {"X-API-Key": API_SECRET}
    ood_cases = [
        {"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "muac_cm": 26.1},
        {"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "muac_cm": 35.0},
        {"age": 25, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Medium", "muac_cm": 13.9},
        {"age": 25, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Medium", "muac_cm": 10.0},
        {"age": 61, "age_unit": "MONTHS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium"},
        {"age": 101, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Medium"},
        {"age": -1, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium"},
        {"age": 15, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "muac_cm": 7.9},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "muac_cm": 45.1},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "weight_kg": 0, "height_cm": 170},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "weight_kg": 301, "height_cm": 170},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "weight_kg": 60, "height_cm": 29},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "weight_kg": 60, "height_cm": 251},
        {"age": 30, "age_unit": "YEARS", "sex": "OTHER", "region": "Urban", "dietary_diversity": "Medium"},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Extreme"},
        {"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "Medium", "food_security_tier": "Starving"},
    ]
    with httpx.Client(base_url=base, headers=headers, timeout=10.0, trust_env=False) as client:
        for p in ood_cases:
            r = client.post("/assess", json=p)
            assert r.status_code == 422, f"Expected 422 for {p}, got {r.status_code}: {r.text}"
    return {"status": "PASS", "ood_cases_rejected_422": len(ood_cases)}


async def run_all_suites() -> dict[str, Any]:
    port = _free_port()
    proc, out_path, err_path = _start_rust_server(port)
    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.perf_counter()
        (suite1, suite5), suite2, suite3, suite4, suite6 = await asyncio.gather(
            suite1_and_suite5_live_holdout(base),
            asyncio.to_thread(suite2_unknown_and_messy, base),
            asyncio.to_thread(suite3_clinical_and_boundaries, base),
            suite4_metamorphic_and_determinism(base),
            asyncio.to_thread(suite6_ood_422, base),
        )
        elapsed = round(time.perf_counter() - t0, 2)
    finally:
        _stop_rust_server(proc, out_path, err_path)

    return {
        "total_elapsed_s": elapsed,
        "suite1": suite1,
        "suite2": suite2,
        "suite3": suite3,
        "suite4": suite4,
        "suite5": suite5,
        "suite6": suite6,
    }


def test_black_box_model_api_stress() -> None:
    report = asyncio.run(run_all_suites())
    for k in ("suite1", "suite2", "suite3", "suite4", "suite5", "suite6"):
        assert report[k]["status"] == "PASS"


if __name__ == "__main__":
    report = asyncio.run(run_all_suites())
    print(json.dumps(report, indent=2))
