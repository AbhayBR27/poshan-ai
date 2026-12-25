use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tower::ServiceExt;

use poshanai_server::inference::FeatureInput;
use poshanai_server::{build_router, AppState, AssessResponse};

fn artifacts_dir() -> PathBuf {
    let local = Path::new("artifacts");
    if local.exists() {
        return local.to_path_buf();
    }
    Path::new("../artifacts").to_path_buf()
}

fn load_state(expected_key_hex: Option<&str>) -> AppState {
    static SHARED: OnceLock<AppState> = OnceLock::new();
    if expected_key_hex.is_none() {
        return SHARED
            .get_or_init(|| {
                AppState::load_from_artifacts(&artifacts_dir(), None)
                    .expect("Failed to load artifacts for tests")
            })
            .clone();
    }
    AppState::load_from_artifacts(&artifacts_dir(), expected_key_hex)
        .expect("Failed to load artifacts for tests")
}

async fn send_req(
    app: &axum::Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
    api_key: Option<&str>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(k) = api_key {
        builder = builder.header("X-API-Key", k);
    }
    let req = if let Some(b) = body {
        builder
            .header("Content-Type", "application/json")
            .body(Body::from(b.to_string()))
            .unwrap()
    } else {
        builder.body(Body::empty()).unwrap()
    };

    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, val)
}

#[tokio::test]
async fn test_health_endpoint() {
    let app = build_router(load_state(None));
    let (status, data) = send_req(&app, Method::GET, "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(data["status"], "ok");
    assert_eq!(data["models_loaded"], true);
    assert_eq!(data["who_lms_months_loaded"], 229);
    assert_eq!(data["runtime"], "rust");
    let tracks: HashSet<String> = data["tracks_available"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        tracks,
        HashSet::from(["standard".to_string(), "muac_assisted".to_string()])
    );

    let (head_status, _) = send_req(&app, Method::HEAD, "/health", None, None).await;
    assert_eq!(head_status, StatusCode::OK);
}

#[tokio::test]
async fn test_community_patterns_endpoint_sums_to_100_and_metadata() {
    let app = build_router(load_state(None));
    let (status, data) = send_req(&app, Method::GET, "/community-patterns", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(data["k"], 4);
    let clusters = data["clusters"].as_array().unwrap();
    assert_eq!(clusters.len(), 4);

    let sil = data["silhouette_score"].as_f64().unwrap();
    assert!(sil.is_finite() && (-1.0..=1.0).contains(&sil));

    for flt in ["all", "rural", "urban", "under5"] {
        let sum: i64 = clusters.iter().map(|c| c["shares"][flt].as_i64().unwrap()).sum();
        assert_eq!(sum, 100, "Filter {flt} did not sum to 100");
    }

    let mut titles = HashSet::new();
    for c in clusters {
        titles.insert(c["title"].as_str().unwrap().to_string());
        if c["shares"]["under5"].as_i64().unwrap() == 0
            && c["centroid_summary"]["mean_age_years"].as_f64().unwrap() > 45.0
        {
            assert!(c["centroid_summary"]["mean_who_zscore"].is_null());
        }
        let diet = c["dietary_diversity_pct"].as_object().unwrap();
        let diet_sum: i64 = diet.values().map(|v| v.as_i64().unwrap()).sum();
        assert_eq!(diet_sum, 100);
        let br = c["bmi_risk_pct"].as_f64().unwrap();
        assert!((0.0..=100.0).contains(&br));
        let act = c["action_category"].as_str().unwrap();
        assert!(["Further Assessment", "Nutrition Education", "Maintain Outreach"].contains(&act));
    }
    assert_eq!(titles.len(), 4);
}

#[tokio::test]
async fn test_assess_standard_track_child() {
    let app = build_router(load_state(None));
    let payload = json!({
        "age": 36,
        "age_unit": "MONTHS",
        "sex": "FEMALE",
        "region": "Sundarpur Block",
        "dietary_diversity": "Low",
        "wealth_quintile": 2,
        "household_size": 5,
        "improved_water": true,
        "improved_sanitation": false
    });
    let (status, val) = send_req(&app, Method::POST, "/assess", Some(payload), None).await;
    assert_eq!(status, StatusCode::OK);
    let data: AssessResponse = serde_json::from_value(val).unwrap();
    assert_eq!(data.source, "AI_MODEL");
    assert_eq!(data.model_track, "standard");
    assert!(data.bmi_interval_80pct[0] <= data.predicted_bmi);
    assert!(data.predicted_bmi <= data.bmi_interval_80pct[1]);
    assert!(data.who_zscore.is_some());
    assert!(["Underweight", "Normal", "Overweight", "Obese"].contains(&data.who_status.as_str()));
    assert!(["NORMAL", "AT_RISK", "NEEDS_ASSESSMENT"].contains(&data.risk_tier.as_str()));
    let prob_sum: f64 = data.class_probabilities.values().sum();
    assert!((prob_sum - 1.0).abs() < 0.02);
    assert!(data.key_factors.len() >= 2);
    assert!(!data.disclaimer.is_empty());
    assert!(data.stunting_risk.is_some());
    assert!(data.wasting_risk.is_some());
    assert!(data.anaemia_risk.is_some());
}

#[tokio::test]
async fn test_assess_muac_track_adult_and_extended_fields() {
    let app = build_router(load_state(None));
    let payload = json!({
        "age": 32,
        "age_unit": "YEARS",
        "sex": "MALE",
        "region": "Rampur Sector 2",
        "dietary_diversity": "High",
        "muac_cm": 31.0,
        "activity_level": "Moderate",
        "recent_fever": false,
        "recent_cough": false,
        "recent_diarrhea": false,
        "diet_rating": "Good"
    });
    let (status, val) = send_req(&app, Method::POST, "/assess", Some(payload), None).await;
    assert_eq!(status, StatusCode::OK);
    let data: AssessResponse = serde_json::from_value(val).unwrap();
    assert_eq!(data.model_track, "muac_assisted");
    assert!(data.who_zscore.is_none());
    assert_eq!(data.reference_standard, "WHO Adult BMI Cutoffs (kg/m²)");
    assert!(data.stunting_risk.is_none());
    assert!(data.wasting_risk.is_none());
    assert!(data.anaemia_risk.is_some());
}

#[tokio::test]
async fn test_assess_physiological_ood_returns_422() {
    let app = build_router(load_state(None));
    let bad_payloads = [
        json!({"age": 61, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Low"}),
        json!({"age": 101, "age_unit": "YEARS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}),
        json!({"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Kalyanpur Rural", "dietary_diversity": "Medium", "muac_cm": 27.0}),
        json!({"age": 28, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High", "muac_cm": 13.5}),
    ];
    for p in bad_payloads {
        let (status, _) = send_req(&app, Method::POST, "/assess", Some(p), None).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
}

#[tokio::test]
async fn test_assess_who_muac_sam_and_mam_overrides_and_boundaries() {
    let app = build_router(load_state(None));
    for (muac, tag) in [(11.0, "SAM"), (11.49, "SAM"), (11.5, "MAM"), (12.0, "MAM"), (12.49, "MAM")] {
        let p = json!({
            "age": 24,
            "age_unit": "MONTHS",
            "sex": "FEMALE",
            "region": "Kalyanpur Rural",
            "dietary_diversity": "High",
            "muac_cm": muac
        });
        let (status, val) = send_req(&app, Method::POST, "/assess", Some(p), None).await;
        assert_eq!(status, StatusCode::OK);
        let body: AssessResponse = serde_json::from_value(val).unwrap();
        assert_eq!(body.who_status, "Underweight");
        assert_eq!(body.risk_tier, "NEEDS_ASSESSMENT");
        assert_eq!(body.confidence, 1.0);
        assert!(!body.low_confidence_flag);
        assert!(body.reference_standard.contains(tag));
        assert!(body.guidance.contains("11.5"));
        assert!(body.key_factors.iter().any(|f| f.to_lowercase().contains("override")));
    }

    // 12.5 cm does not override; 5 months does not override
    let non_ov = json!({"age": 24, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Kalyanpur Rural", "dietary_diversity": "High", "muac_cm": 12.5});
    let (_, val1) = send_req(&app, Method::POST, "/assess", Some(non_ov), None).await;
    let b1: AssessResponse = serde_json::from_value(val1).unwrap();
    assert!(!b1.reference_standard.contains("SAM") && !b1.reference_standard.contains("MAM"));

    let infant = json!({"age": 5, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Kalyanpur Rural", "dietary_diversity": "High", "muac_cm": 11.0});
    let (_, val2) = send_req(&app, Method::POST, "/assess", Some(infant), None).await;
    let b2: AssessResponse = serde_json::from_value(val2).unwrap();
    assert!(!b2.reference_standard.contains("SAM"));
}

#[tokio::test]
async fn test_assess_low_confidence_guardrail_and_track2_low_conf() {
    let mut state = load_state(None);
    // Ordered as WHO_CLASSES = ["Underweight", "Normal", "Overweight", "Obese"]
    state.test_status_override = Some(Arc::new(|| vec![0.10, 0.42, 0.28, 0.20]));
    let app = build_router(state);

    let (status, val) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({"age": 8, "age_unit": "YEARS", "sex": "MALE", "region": "Nandigram East", "dietary_diversity": "Medium"})),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let data: AssessResponse = serde_json::from_value(val).unwrap();
    assert!(data.low_confidence_flag);
    assert!(data.guidance.to_lowercase().contains("direct"));

    let mut state2 = load_state(None);
    state2.test_status_override = Some(Arc::new(|| vec![0.02, 0.34, 0.16, 0.48]));
    let app2 = build_router(state2);
    let (status2, val2) = send_req(
        &app2,
        Method::POST,
        "/assess",
        Some(json!({"age": 30, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "High", "muac_cm": 33.0})),
        None,
    )
    .await;
    assert_eq!(status2, StatusCode::OK);
    let data2: AssessResponse = serde_json::from_value(val2).unwrap();
    assert_eq!(data2.model_track, "muac_assisted");
    assert!(data2.low_confidence_flag);
    assert_eq!(data2.risk_tier, "AT_RISK");
}

#[tokio::test]
async fn test_cqr_and_multipliers_and_boundary_ages() {
    let state = load_state(None);
    for tname in ["standard", "muac_assisted"] {
        let track = &state.bundle.metadata.tracks[tname];
        assert_eq!(track.cqr_margins_by_band.len(), 3);
        for band in ["<=60m", "61-228m", ">228m"] {
            assert!(track.cqr_margins_by_band.contains_key(band));
            if tname == "standard" {
                for &m in track.bands[band].class_multipliers.values() {
                    assert!((1.0..=4.0).contains(&m));
                }
            }
        }
    }

    let app = build_router(state);
    for p in [
        json!({"age": 0, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}),
        json!({"age": 60, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"}),
        json!({"age": 36, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "muac_cm": 26.0}),
        json!({"age": 25, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High", "muac_cm": 14.0}),
    ] {
        let (st, _) = send_req(&app, Method::POST, "/assess", Some(p), None).await;
        assert_eq!(st, StatusCode::OK);
    }

    let (_, v19) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({"age": 19, "age_unit": "YEARS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"})),
        None,
    )
    .await;
    assert!(!v19["who_zscore"].is_null());

    let (_, v20) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({"age": 20, "age_unit": "YEARS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium"})),
        None,
    )
    .await;
    assert!(v20["who_zscore"].is_null());

    let (st_ood, _) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({"age": 25, "age_unit": "YEARS", "sex": "FEMALE", "region": "Rampur Sector 2", "dietary_diversity": "High", "muac_cm": 13.9})),
        None,
    )
    .await;
    assert_eq!(st_ood, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn test_assess_direct_who_infant_adult_sam_and_single_weight() {
    let app = build_router(load_state(None));
    let (st_inf, val_inf) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({
            "age": 12,
            "age_unit": "MONTHS",
            "sex": "MALE",
            "region": "Sundarpur Block",
            "dietary_diversity": "Medium",
            "weight_kg": 9.65,
            "height_cm": 75.7,
            "head_circumference_cm": 46.1
        })),
        None,
    )
    .await;
    assert_eq!(st_inf, StatusCode::OK);
    let infant: AssessResponse = serde_json::from_value(val_inf).unwrap();
    assert_eq!(infant.source, "WHO_DIRECT");
    assert_eq!(infant.model_track, "direct_who");
    let expected_bmi = ((9.65 / (0.757_f64.powi(2))) * 100.0).round() / 100.0;
    assert_eq!(infant.predicted_bmi, expected_bmi);
    assert_eq!(infant.bmi_interval_80pct, [expected_bmi, expected_bmi]);
    assert_eq!(infant.confidence, 1.0);
    assert!(!infant.low_confidence_flag);
    assert_eq!(infant.who_status, "Normal");
    assert!(infant.who_zscore.is_some());
    assert!(infant.key_factors.contains(&"Exact direct measurement".to_string()));
    let ez = infant.extra_zscores.unwrap();
    assert!(ez.waz.unwrap().abs() < 0.25);
    assert!(ez.laz.unwrap().abs() < 0.25);
    assert!(ez.wlz.unwrap().abs() < 0.25);
    assert!(ez.hcz.unwrap().abs() < 0.25);

    let (st_ad, val_ad) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({
            "age": 35,
            "age_unit": "YEARS",
            "sex": "FEMALE",
            "region": "Rampur Sector 2",
            "dietary_diversity": "High",
            "weight_kg": 72.0,
            "height_cm": 160.0
        })),
        None,
    )
    .await;
    assert_eq!(st_ad, StatusCode::OK);
    let adult: AssessResponse = serde_json::from_value(val_ad).unwrap();
    assert_eq!(adult.model_track, "direct_who");
    assert_eq!(adult.predicted_bmi, 28.12);
    assert!(adult.who_zscore.is_none());
    assert!(adult.extra_zscores.is_none());
    assert_eq!(adult.who_status, "Overweight");
    assert_eq!(adult.risk_tier, "AT_RISK");

    let (st_sam, val_sam) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({
            "age": 24,
            "age_unit": "MONTHS",
            "sex": "FEMALE",
            "region": "Kalyanpur Rural",
            "dietary_diversity": "High",
            "weight_kg": 12.0,
            "height_cm": 86.0,
            "muac_cm": 11.2
        })),
        None,
    )
    .await;
    assert_eq!(st_sam, StatusCode::OK);
    let sam: AssessResponse = serde_json::from_value(val_sam).unwrap();
    assert_eq!(sam.source, "WHO_DIRECT");
    assert_eq!(sam.who_status, "Underweight");
    assert_eq!(sam.risk_tier, "NEEDS_ASSESSMENT");
    assert_eq!(sam.confidence, 1.0);
    assert!(sam.reference_standard.contains("SAM"));
    assert!(sam.extra_zscores.unwrap().hcz.is_none());

    // Single weight without height routes to ML standard track without leakage
    let (st_wt, val_wt) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({
            "age": 36,
            "age_unit": "MONTHS",
            "sex": "FEMALE",
            "region": "Sundarpur Block",
            "dietary_diversity": "Low",
            "weight_kg": 14.0
        })),
        None,
    )
    .await;
    assert_eq!(st_wt, StatusCode::OK);
    let wt_only: AssessResponse = serde_json::from_value(val_wt).unwrap();
    assert_eq!(wt_only.source, "AI_MODEL");
    assert_eq!(wt_only.model_track, "standard");
    assert!(wt_only.extra_zscores.is_none());
}

#[tokio::test]
async fn test_assess_direct_anthropometry_ood_422() {
    let app = build_router(load_state(None));
    let bad = [
        json!({"age": 12, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 0.4, "height_cm": 75.0}),
        json!({"age": 30, "age_unit": "YEARS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 301.0, "height_cm": 175.0}),
        json!({"age": 12, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 9.0, "height_cm": 29.0}),
        json!({"age": 30, "age_unit": "YEARS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "weight_kg": 65.0, "height_cm": 251.0}),
        json!({"age": 12, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "head_circumference_cm": 19.0}),
        json!({"age": 12, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "head_circumference_cm": 66.0}),
        json!({"age": 25, "age_unit": "MONTHS", "sex": "MALE", "region": "Sundarpur Block", "dietary_diversity": "Medium", "head_circumference_cm": 48.0}),
    ];
    for p in bad {
        let (st, _) = send_req(&app, Method::POST, "/assess", Some(p), None).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    }
}

#[tokio::test]
async fn test_track1_never_escalates_and_track2_high_conf_obese() {
    let app = build_router(load_state(None));
    for p in [
        json!({"age": 55, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Low", "activity_level": "Low"}),
        json!({"age": 65, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "Medium", "activity_level": "Low"}),
        json!({"age": 22, "age_unit": "YEARS", "sex": "MALE", "region": "Urban", "dietary_diversity": "High"}),
    ] {
        let (st, val) = send_req(&app, Method::POST, "/assess", Some(p), None).await;
        assert_eq!(st, StatusCode::OK);
        let body: AssessResponse = serde_json::from_value(val).unwrap();
        assert_eq!(body.model_track, "standard");
        assert_ne!(body.risk_tier, "NEEDS_ASSESSMENT");
        if body.low_confidence_flag || body.who_status == "Underweight" || body.who_status == "Obese" {
            assert_eq!(body.risk_tier, "AT_RISK");
            assert!(body.guidance.to_lowercase().contains("estimate only"));
        }
    }

    let (st_t2, val_t2) = send_req(
        &app,
        Method::POST,
        "/assess",
        Some(json!({"age": 30, "age_unit": "YEARS", "sex": "FEMALE", "region": "Urban", "dietary_diversity": "High", "muac_cm": 38.0})),
        None,
    )
    .await;
    assert_eq!(st_t2, StatusCode::OK);
    let body_t2: AssessResponse = serde_json::from_value(val_t2).unwrap();
    assert_eq!(body_t2.model_track, "muac_assisted");
    assert_eq!(body_t2.who_status, "Obese");
    assert!(!body_t2.low_confidence_flag);
    assert!(body_t2.confidence >= 0.55);
    assert_eq!(body_t2.risk_tier, "NEEDS_ASSESSMENT");
}

#[tokio::test]
async fn test_api_key_verification_when_configured() {
    let secret = "test-poshan-secret";
    let mut hasher = Sha256::new();
    hasher.update(secret.as_bytes());
    let key_hex = hex::encode(hasher.finalize());
    let app = build_router(load_state(Some(&key_hex)));

    assert_eq!(send_req(&app, Method::GET, "/health", None, None).await.0, StatusCode::OK);
    assert_eq!(send_req(&app, Method::GET, "/community-patterns", None, None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(send_req(&app, Method::GET, "/community-patterns", None, Some("wrong")).await.0, StatusCode::FORBIDDEN);
    assert_eq!(send_req(&app, Method::GET, "/community-patterns", None, Some(secret)).await.0, StatusCode::OK);

    let payload = json!({"age": 36, "age_unit": "MONTHS", "sex": "FEMALE", "region": "Sundarpur Block", "dietary_diversity": "Low"});
    assert_eq!(send_req(&app, Method::POST, "/assess", Some(payload.clone()), None).await.0, StatusCode::UNAUTHORIZED);
    assert_eq!(send_req(&app, Method::POST, "/assess", Some(payload.clone()), Some("wrong")).await.0, StatusCode::FORBIDDEN);
    assert_eq!(send_req(&app, Method::POST, "/assess", Some(payload), Some(secret)).await.0, StatusCode::OK);
}

#[derive(Debug, Deserialize)]
struct ParityAux {
    stunting_prob: Option<f64>,
    wasting_prob: Option<f64>,
    anaemia_prob: f64,
}

#[derive(Debug, Deserialize)]
struct ParityExpected {
    source: String,
    model_track: String,
    predicted_bmi: f64,
    bmi_interval_80pct: [f64; 2],
    who_zscore: Option<f64>,
    class_probabilities: HashMap<String, f64>,
    raw_class_probabilities: Option<HashMap<String, f64>>,
    auxiliary_risks: ParityAux,
}

#[derive(Debug, Deserialize)]
struct ParityVector {
    case_id: String,
    category: String,
    raw_inputs: HashMap<String, Value>,
    expected: ParityExpected,
}

#[derive(Debug, Deserialize)]
struct ParityFile {
    count: usize,
    vectors: Vec<ParityVector>,
}

fn opt_str(m: &HashMap<String, Value>, key: &str) -> Option<String> {
    m.get(key).and_then(|v| v.as_str()).map(|s| s.to_string())
}

fn opt_f64(m: &HashMap<String, Value>, key: &str) -> Option<f64> {
    m.get(key).and_then(|v| v.as_f64())
}

#[test]
fn test_parity_100_real_holdout_vectors_within_1e5() {
    let state = load_state(None);
    let pv_path = artifacts_dir().join("rust_bundle").join("parity_vectors.json");
    let pv_text = std::fs::read_to_string(&pv_path).expect("Failed to read parity_vectors.json");
    let pv: ParityFile = serde_json::from_str(&pv_text).expect("Failed to parse parity_vectors.json");
    assert_eq!(pv.count, 100);
    assert_eq!(pv.vectors.len(), 100);

    let tol = 1e-5;
    for vec in &pv.vectors {
        let r = &vec.raw_inputs;
        let age_months = opt_f64(r, "age_months").unwrap();
        let age_years = opt_f64(r, "age_years").unwrap();
        let sex = opt_str(r, "sex").unwrap();
        let region = opt_str(r, "region").unwrap();

        let feat_input = FeatureInput {
            age_months,
            age_years,
            sex: sex.clone(),
            region,
            urban_rural: opt_str(r, "urban_rural"),
            dietary_diversity: opt_str(r, "dietary_diversity"),
            food_security_tier: opt_str(r, "food_security_tier"),
            activity_level: opt_str(r, "activity_level"),
            diet_quality_rating: opt_str(r, "diet_quality_rating"),
            recent_illness: opt_str(r, "recent_illness"),
            wealth_quintile: opt_f64(r, "wealth_quintile"),
            household_size: opt_f64(r, "household_size"),
            improved_water: opt_f64(r, "improved_water"),
            improved_sanitation: opt_f64(r, "improved_sanitation"),
            food_groups_count: opt_f64(r, "food_groups_count"),
            ever_breastfed: opt_f64(r, "ever_breastfed"),
            meals_out_per_week: opt_f64(r, "meals_out_per_week"),
            illness_fever: opt_f64(r, "illness_fever"),
            illness_cough: opt_f64(r, "illness_cough"),
            illness_diarrhea: opt_f64(r, "illness_diarrhea"),
            muac_cm: opt_f64(r, "muac_cm"),
            muac_age_ratio: opt_f64(r, "muac_age_ratio"),
        };

        let aux = state.bundle.predict_auxiliary(&feat_input).unwrap();
        assert!(
            (aux.anaemia_risk - vec.expected.auxiliary_risks.anaemia_prob).abs() < tol,
            "{} anaemia mismatch: rust={} py={}",
            vec.case_id,
            aux.anaemia_risk,
            vec.expected.auxiliary_risks.anaemia_prob
        );
        if let Some(exp_stunt) = vec.expected.auxiliary_risks.stunting_prob {
            let rs = aux.stunting_risk.unwrap();
            assert!((rs - exp_stunt).abs() < tol, "{} stunting mismatch", vec.case_id);
        } else {
            assert!(aux.stunting_risk.is_none());
        }
        if let Some(exp_waste) = vec.expected.auxiliary_risks.wasting_prob {
            let rw = aux.wasting_risk.unwrap();
            assert!((rw - exp_waste).abs() < tol, "{} wasting mismatch", vec.case_id);
        } else {
            assert!(aux.wasting_risk.is_none());
        }

        if vec.expected.source == "AI_MODEL" {
            let pred = state
                .bundle
                .predict_track(&vec.expected.model_track, &feat_input)
                .unwrap();
            assert!(
                (pred.predicted_bmi - vec.expected.predicted_bmi).abs() < tol,
                "{} ({}) BMI mismatch: rust={} py={}",
                vec.case_id,
                vec.category,
                pred.predicted_bmi,
                vec.expected.predicted_bmi
            );
            assert!(
                (pred.bmi_interval_80pct[0] - vec.expected.bmi_interval_80pct[0]).abs() < tol,
                "{} q10 mismatch",
                vec.case_id
            );
            assert!(
                (pred.bmi_interval_80pct[1] - vec.expected.bmi_interval_80pct[1]).abs() < tol,
                "{} q90 mismatch",
                vec.case_id
            );
            if let Some(raw_exp) = &vec.expected.raw_class_probabilities {
                for (cls, &ep) in raw_exp {
                    let rp = pred.raw_class_probabilities[cls];
                    assert!((rp - ep).abs() < tol, "{} raw prob {} mismatch", vec.case_id, cls);
                }
            }
            for (cls, &ep) in &vec.expected.class_probabilities {
                let rp = pred.class_probabilities[cls];
                assert!(
                    (rp - ep).abs() < tol,
                    "{} calibrated prob {} mismatch: rust={} py={}",
                    vec.case_id,
                    cls,
                    rp,
                    ep
                );
            }
            if let Some(exp_z) = vec.expected.who_zscore {
                let rz = state.who.compute_bmifa_zscore(pred.predicted_bmi, age_months, &sex).unwrap();
                let rz_round = (rz * 1000.0).round() / 1000.0;
                assert!((rz_round - exp_z).abs() <= 0.001, "{} zscore mismatch: {rz_round} vs {exp_z}", vec.case_id);
            }
        } else {
            let wt = opt_f64(r, "weight_kg").unwrap();
            let ht = opt_f64(r, "height_cm").unwrap();
            let bmi = wt / ((ht / 100.0).powi(2));
            assert!((bmi - vec.expected.predicted_bmi).abs() < tol, "{} direct BMI mismatch", vec.case_id);
            if let Some(exp_z) = vec.expected.who_zscore {
                let rz = state.who.compute_bmifa_zscore(bmi, age_months, &sex).unwrap();
                let rz_round = (rz * 1000.0).round() / 1000.0;
                assert!((rz_round - exp_z).abs() <= 0.001, "{} direct zscore mismatch", vec.case_id);
            }
        }
    }
}
