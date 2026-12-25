pub mod inference;
pub mod who;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, FromRequest, Request, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER, X_CONTENT_TYPE_OPTIONS, X_FRAME_OPTIONS};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tower_http::cors::{Any, CorsLayer};

use crate::inference::{FeatureInput, RustBundle};
use crate::who::{reference_standard_for_age, ExtraZScores, WhoTables};

pub type StatusOverrideFn = dyn Fn() -> Vec<f64> + Send + Sync;

const MAX_BODY_BYTES: usize = 64 * 1024;
const AUTH_RATE_WINDOW: Duration = Duration::from_secs(30);
const AUTH_RATE_MAX_FAILURES: usize = 15;

#[derive(Debug, Default)]
pub struct AuthRateLimiter {
    failures: HashMap<String, VecDeque<Instant>>,
}

impl AuthRateLimiter {
    fn prune(&mut self, key: &str, now: Instant) {
        if let Some(q) = self.failures.get_mut(key) {
            while let Some(&front) = q.front() {
                if now.duration_since(front) > AUTH_RATE_WINDOW {
                    q.pop_front();
                } else {
                    break;
                }
            }
            if q.is_empty() {
                self.failures.remove(key);
            }
        }
    }

    pub fn is_limited(&mut self, key: &str) -> bool {
        let now = Instant::now();
        self.prune(key, now);
        self.failures
            .get(key)
            .map(|q| q.len() >= AUTH_RATE_MAX_FAILURES)
            .unwrap_or(false)
    }

    pub fn record_failure(&mut self, key: &str) -> bool {
        let now = Instant::now();
        self.prune(key, now);
        let q = self.failures.entry(key.to_string()).or_default();
        q.push_back(now);
        q.len() > AUTH_RATE_MAX_FAILURES
    }
}

#[derive(Clone)]
pub struct AppState {
    pub bundle: Arc<RustBundle>,
    pub who: Arc<WhoTables>,
    pub community_patterns: Arc<serde_json::Value>,
    pub expected_key_sha256: Option<[u8; 32]>,
    pub auth_limiter: Arc<Mutex<AuthRateLimiter>>,
    pub test_status_override: Option<Arc<StatusOverrideFn>>,
}

impl AppState {
    pub fn load_from_artifacts(artifacts_dir: &Path, expected_key_hex: Option<&str>) -> Result<Self, String> {
        let bundle = RustBundle::load(&artifacts_dir.join("rust_bundle"))?;
        let who = WhoTables::load(
            &artifacts_dir.join("who_lms_bmi_0_228m.json"),
            Some(&artifacts_dir.join("who_lms_0_24m_extra.json")),
        )?;
        let cp_text = std::fs::read_to_string(artifacts_dir.join("community_patterns.json"))
            .map_err(|e| format!("Failed to read community_patterns.json: {e}"))?;
        let community_patterns: serde_json::Value = serde_json::from_str(&cp_text)
            .map_err(|e| format!("Failed to parse community_patterns.json: {e}"))?;

        let meta = &bundle.metadata;
        for req_tpl in [
            "SAM_OVERRIDE",
            "MAM_OVERRIDE",
            "LOW_CONFIDENCE",
            "ESTIMATE_ONLY",
            "Underweight",
            "Normal",
            "Overweight",
            "Obese",
        ] {
            if !meta.guidance_templates.contains_key(req_tpl) {
                return Err(format!("Missing guidance template '{req_tpl}' in metadata.json"));
            }
        }
        for cls in ["Underweight", "Normal", "Overweight", "Obese"] {
            if !meta.who_to_risk_tier.contains_key(cls) {
                return Err(format!("Missing who_to_risk_tier['{cls}'] in metadata.json"));
            }
        }

        let expected_key_sha256 = match expected_key_hex.map(str::trim).filter(|s| !s.is_empty()) {
            Some(hex_str) => {
                let bytes = hex::decode(hex_str.to_ascii_lowercase())
                    .map_err(|e| format!("Invalid POSHAN_API_KEY_SHA256 hex: {e}"))?;
                let arr: [u8; 32] = bytes
                    .try_into()
                    .map_err(|_| "POSHAN_API_KEY_SHA256 must be 32 bytes (64 hex chars)".to_string())?;
                Some(arr)
            }
            None => None,
        };

        Ok(Self {
            bundle: Arc::new(bundle),
            who: Arc::new(who),
            community_patterns: Arc::new(community_patterns),
            expected_key_sha256,
            auth_limiter: Arc::new(Mutex::new(AuthRateLimiter::default())),
            test_status_override: None,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum AgeUnit {
    Years,
    Months,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Sex {
    Female,
    Male,
}

impl Sex {
    pub fn as_str(&self) -> &'static str {
        match self {
            Sex::Female => "FEMALE",
            Sex::Male => "MALE",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub enum DietaryDiversity {
    Low,
    Medium,
    High,
}

impl DietaryDiversity {
    pub fn as_str(&self) -> &'static str {
        match self {
            DietaryDiversity::Low => "Low",
            DietaryDiversity::Medium => "Medium",
            DietaryDiversity::High => "High",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub enum FoodSecurityTier {
    High,
    Marginal,
    Low,
    VeryLow,
}

impl FoodSecurityTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            FoodSecurityTier::High => "High",
            FoodSecurityTier::Marginal => "Marginal",
            FoodSecurityTier::Low => "Low",
            FoodSecurityTier::VeryLow => "VeryLow",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub enum ActivityLevel {
    Low,
    Moderate,
    High,
}

impl ActivityLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            ActivityLevel::Low => "Low",
            ActivityLevel::Moderate => "Moderate",
            ActivityLevel::High => "High",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AssessRequest {
    pub age: f64,
    pub age_unit: AgeUnit,
    pub sex: Sex,
    pub region: String,
    pub dietary_diversity: DietaryDiversity,

    pub weight_kg: Option<f64>,
    pub height_cm: Option<f64>,
    pub head_circumference_cm: Option<f64>,
    pub muac_cm: Option<f64>,
    pub wealth_quintile: Option<i64>,
    pub household_size: Option<i64>,
    pub food_security_tier: Option<FoodSecurityTier>,
    pub improved_water: Option<bool>,
    pub improved_sanitation: Option<bool>,
    pub activity_level: Option<ActivityLevel>,

    pub recent_fever: Option<bool>,
    pub recent_cough: Option<bool>,
    pub recent_diarrhea: Option<bool>,
    #[serde(alias = "diet_quality_rating")]
    pub diet_rating: Option<String>,
    pub ever_breastfed: Option<bool>,
    pub food_groups_count: Option<f64>,
    pub meals_out_per_week: Option<f64>,
    pub urban_rural: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssessResponse {
    pub source: String,
    pub model_track: String,
    pub predicted_bmi: f64,
    pub bmi_interval_80pct: [f64; 2],
    pub metric_label: String,
    pub who_zscore: Option<f64>,
    pub extra_zscores: Option<ExtraZScores>,
    pub who_status: String,
    pub risk_tier: String,
    pub confidence: f64,
    pub low_confidence_flag: bool,
    pub class_probabilities: BTreeMap<String, f64>,
    pub reference_standard: String,
    pub key_factors: Vec<String>,
    pub guidance: String,
    pub disclaimer: String,
    pub stunting_risk: Option<f64>,
    pub wasting_risk: Option<f64>,
    pub anaemia_risk: Option<f64>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    service: &'static str,
    models_loaded: bool,
    tracks_available: [&'static str; 2],
    who_lms_months_loaded: usize,
    runtime: &'static str,
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    detail: String,
}

pub struct ApiError {
    pub status: StatusCode,
    pub detail: String,
    pub retry_after: Option<&'static str>,
}

impl ApiError {
    fn new(status: StatusCode, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
            retry_after: None,
        }
    }

    fn too_many_requests() -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            detail: "Too many invalid authentication attempts. Please retry later.".to_string(),
            retry_after: Some("30"),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut resp = (self.status, Json(ErrorBody { detail: self.detail })).into_response();
        if let Some(ra) = self.retry_after {
            if let Ok(val) = HeaderValue::from_str(ra) {
                resp.headers_mut().insert(RETRY_AFTER, val);
            }
        }
        resp
    }
}

pub struct SafeJson<T>(pub T);

impl<S, T> FromRequest<S> for SafeJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(val)) => Ok(SafeJson(val)),
            Err(JsonRejection::BytesRejection(_)) => Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request payload exceeds 64 KB limit.",
            )),
            Err(JsonRejection::JsonDataError(_)) => Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Invalid request payload fields or types.",
            )),
            Err(JsonRejection::JsonSyntaxError(_))
            | Err(JsonRejection::MissingJsonContentType(_)) => Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "Malformed JSON request body.",
            )),
            Err(_) => Err(ApiError::new(
                StatusCode::BAD_REQUEST,
                "Invalid request payload.",
            )),
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::HEAD, Method::POST, Method::OPTIONS])
        .allow_headers([CONTENT_TYPE, HeaderName::from_static("x-api-key")])
        .allow_credentials(false);

    let protected_routes = Router::new()
        .route("/community-patterns", get(community_patterns))
        .route("/assess", post(assess))
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware));

    Router::new()
        .route("/", get(health).head(health))
        .route("/health", get(health).head(health))
        .merge(protected_routes)
        .fallback(not_found_handler)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(cors)
        .layer(middleware::from_fn(security_headers))
        .layer(middleware::from_fn(log_requests))
        .with_state(state)
}

async fn auth_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    if let Err(err) = verify_api_key(&state, req.headers()) {
        // Drain small request bodies (<= 4 KB) so keep-alive clients cleanly receive 401/403/429 without TCP RST
        let (_parts, body) = req.into_parts();
        let drained = axum::body::to_bytes(body, 4096).await.is_ok();
        let mut resp = err.into_response();
        if !drained {
            resp.headers_mut().insert(
                axum::http::header::CONNECTION,
                HeaderValue::from_static("close"),
            );
        }
        return resp;
    }
    next.run(req).await
}

async fn not_found_handler() -> ApiError {
    ApiError::new(StatusCode::NOT_FOUND, "Not found.")
}

async fn security_headers(req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        HeaderName::from_static("strict-transport-security"),
        HeaderValue::from_static("max-age=31536000; includeSubDomains"),
    );
    headers.insert(
        X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

async fn log_requests(req: Request, next: Next) -> Response {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let start = Instant::now();
    let resp = next.run(req).await;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    println!("REQ {} {} -> {} ({:.0}ms)", method, path, resp.status().as_u16(), ms);
    resp
}

fn client_rate_key(headers: &HeaderMap) -> String {
    if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
        if let Some(first_ip) = xff.split(',').next().map(str::trim).filter(|s| !s.is_empty()) {
            return first_ip.to_string();
        }
    }
    "local".to_string()
}

fn verify_api_key(state: &AppState, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(expected) = state.expected_key_sha256 else {
        return Ok(());
    };
    let rate_key = client_rate_key(headers);
    if let Ok(mut lim) = state.auth_limiter.lock() {
        if lim.is_limited(&rate_key) {
            return Err(ApiError::too_many_requests());
        }
    }

    let mut key_iter = headers.get_all("X-API-Key").iter();
    let Some(first_val) = key_iter.next() else {
        if let Ok(mut lim) = state.auth_limiter.lock() {
            if lim.record_failure(&rate_key) {
                return Err(ApiError::too_many_requests());
            }
        }
        return Err(ApiError::new(StatusCode::UNAUTHORIZED, "Missing X-API-Key header."));
    };
    if key_iter.next().is_some() {
        if let Ok(mut lim) = state.auth_limiter.lock() {
            if lim.record_failure(&rate_key) {
                return Err(ApiError::too_many_requests());
            }
        }
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "Duplicate X-API-Key headers are not allowed.",
        ));
    }

    let Ok(provided) = first_val.to_str() else {
        if let Ok(mut lim) = state.auth_limiter.lock() {
            if lim.record_failure(&rate_key) {
                return Err(ApiError::too_many_requests());
            }
        }
        return Err(ApiError::new(StatusCode::FORBIDDEN, "Invalid API key."));
    };

    if provided.is_empty() || !provided.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
        if let Ok(mut lim) = state.auth_limiter.lock() {
            if lim.record_failure(&rate_key) {
                return Err(ApiError::too_many_requests());
            }
        }
        return Err(ApiError::new(StatusCode::FORBIDDEN, "Invalid API key."));
    }

    let mut hasher = Sha256::new();
    hasher.update(provided.as_bytes());
    let digest: [u8; 32] = hasher.finalize().into();
    if bool::from(digest.ct_eq(&expected)) {
        Ok(())
    } else {
        if let Ok(mut lim) = state.auth_limiter.lock() {
            if lim.record_failure(&rate_key) {
                return Err(ApiError::too_many_requests());
            }
        }
        Err(ApiError::new(StatusCode::FORBIDDEN, "Invalid API key."))
    }
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        service: "PoshanAI Screening API",
        models_loaded: true,
        tracks_available: ["standard", "muac_assisted"],
        who_lms_months_loaded: state.who.months_loaded(),
        runtime: "rust",
    })
}

async fn community_patterns(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiError> {
    verify_api_key(&state, &headers)?;
    Ok(Json((*state.community_patterns).clone()))
}

fn validate_physiological_bounds(req: &AssessRequest) -> Result<(f64, f64), ApiError> {
    if req.region.trim().is_empty() {
        return Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "region must not be empty."));
    }
    if let Some(wq) = req.wealth_quintile {
        if !(1..=5).contains(&wq) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "wealth_quintile must be between 1 and 5.",
            ));
        }
    }
    if let Some(hs) = req.household_size {
        if !(1..=50).contains(&hs) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "household_size must be between 1 and 50.",
            ));
        }
    }

    if !req.age.is_finite() || req.age < 0.0 {
        return Err(ApiError::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Age must be a non-negative finite number.",
        ));
    }

    let (age_months, age_years) = match req.age_unit {
        AgeUnit::Months => {
            if req.age > 60.0 {
                return Err(ApiError::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "Physiological OOD: age cannot exceed 60 when age_unit='MONTHS'. Use YEARS for older individuals.",
                ));
            }
            (req.age, req.age / 12.0)
        }
        AgeUnit::Years => {
            if req.age > 100.0 {
                return Err(ApiError::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "Physiological OOD: age cannot exceed 100 when age_unit='YEARS'.",
                ));
            }
            (req.age * 12.0, req.age)
        }
    };

    if let Some(wt) = req.weight_kg {
        if !wt.is_finite() || !(0.5..=300.0).contains(&wt) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Physiological OOD: weight_kg must be within [0.5, 300.0] kg.",
            ));
        }
    }
    if let Some(ht) = req.height_cm {
        if !ht.is_finite() || !(30.0..=250.0).contains(&ht) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Physiological OOD: height_cm must be within [30.0, 250.0] cm.",
            ));
        }
    }
    if let Some(hc) = req.head_circumference_cm {
        if age_months > 24.0 {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Physiological OOD: head_circumference_cm is only applicable for ages 0–24 months.",
            ));
        }
        if !hc.is_finite() || !(20.0..=65.0).contains(&hc) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Physiological OOD: head_circumference_cm must be within [20.0, 65.0] cm.",
            ));
        }
    }
    if let Some(muac) = req.muac_cm {
        if !muac.is_finite() || !(8.0..=45.0).contains(&muac) {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Physiological OOD: muac_cm must be within [8.0, 45.0] cm.",
            ));
        }
        if age_months < 60.0 && muac > 26.0 {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Physiological OOD: MUAC > 26.0 cm is outside physiological bounds for under-5 children.",
            ));
        }
        if age_months >= 240.0 && muac < 14.0 {
            return Err(ApiError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Physiological OOD: MUAC < 14.0 cm is outside physiological bounds for adults (20+ years).",
            ));
        }
    }

    Ok((age_months, age_years))
}

#[inline]
fn round_n(val: f64, decimals: i32) -> f64 {
    let factor = 10_f64.powi(decimals);
    (val * factor).round() / factor
}

fn build_key_factors(
    req: &AssessRequest,
    age_months: f64,
    muac_override: Option<&str>,
    direct_who: bool,
) -> Vec<String> {
    let mut factors = Vec::new();
    if direct_who {
        factors.push("Exact direct measurement".to_string());
        if age_months < 24.0 {
            factors.push("WHO 0–24m recumbent length basis (±0.7 cm if measured standing)".to_string());
        }
    }
    if let Some("SAM") = muac_override {
        if let Some(m) = req.muac_cm {
            factors.push(format!(
                "MUAC {m:.1} cm is below the WHO SAM threshold (< 11.5 cm) for 6–59 months"
            ));
        }
        factors.push(
            "WHO MUAC screening rules override statistical BMI extrapolation when acute malnutrition thresholds are met".to_string(),
        );
    } else if let Some("MAM") = muac_override {
        if let Some(m) = req.muac_cm {
            factors.push(format!(
                "MUAC {m:.1} cm falls in the WHO MAM range (11.5–12.4 cm) for 6–59 months"
            ));
        }
        factors.push(
            "WHO MUAC screening rules override statistical BMI extrapolation when acute malnutrition thresholds are met".to_string(),
        );
    } else if let Some(m) = req.muac_cm {
        let mode = if direct_who { "direct+MUAC" } else { "MUAC-assisted model" };
        factors.push(format!("MUAC measurement ({m:.1} cm) used by {mode}"));
    }

    factors.push(format!("{} dietary diversity reported", req.dietary_diversity.as_str()));

    if age_months <= 60.0 {
        factors.push(format!("Early-childhood screening window ({age_months:.0} months)"));
    } else if age_months <= 228.0 {
        factors.push(format!(
            "School-age / adolescent growth reference ({:.1} years)",
            age_months / 12.0
        ));
    } else {
        factors.push(format!(
            "Adult screening benchmark ({:.1} years)",
            age_months / 12.0
        ));
    }

    if let Some(fst) = &req.food_security_tier {
        if matches!(fst, FoodSecurityTier::Low | FoodSecurityTier::VeryLow) {
            factors.push(format!("Household food security tier: {}", fst.as_str()));
        }
    } else if req.improved_water == Some(false) || req.improved_sanitation == Some(false) {
        factors.push("Unimproved household water or sanitation indicator reported".to_string());
    }

    factors.truncate(4);
    factors
}

fn build_feature_input(req: &AssessRequest, age_months: f64, age_years: f64) -> FeatureInput {
    let bool_to_f64 = |b: Option<bool>| b.map(|v| if v { 1.0 } else { 0.0 });

    let recent_illness = if req.recent_diarrhea.is_some()
        || req.recent_fever.is_some()
        || req.recent_cough.is_some()
    {
        if req.recent_diarrhea == Some(true) {
            Some("Diarrhea".to_string())
        } else if req.recent_fever == Some(true) {
            Some("Fever".to_string())
        } else if req.recent_cough == Some(true) {
            Some("Cough".to_string())
        } else {
            Some("NoIllness".to_string())
        }
    } else {
        None
    };

    FeatureInput {
        age_months,
        age_years,
        sex: req.sex.as_str().to_string(),
        region: req.region.clone(),
        urban_rural: req.urban_rural.clone(),
        dietary_diversity: Some(req.dietary_diversity.as_str().to_string()),
        food_security_tier: req.food_security_tier.as_ref().map(|v| v.as_str().to_string()),
        activity_level: req.activity_level.as_ref().map(|v| v.as_str().to_string()),
        diet_quality_rating: req.diet_rating.clone(),
        recent_illness,
        wealth_quintile: req.wealth_quintile.map(|v| v as f64),
        household_size: req.household_size.map(|v| v as f64),
        improved_water: bool_to_f64(req.improved_water),
        improved_sanitation: bool_to_f64(req.improved_sanitation),
        food_groups_count: req.food_groups_count.filter(|v| v.is_finite()),
        ever_breastfed: bool_to_f64(req.ever_breastfed),
        meals_out_per_week: req.meals_out_per_week.filter(|v| v.is_finite()),
        illness_fever: bool_to_f64(req.recent_fever),
        illness_cough: bool_to_f64(req.recent_cough),
        illness_diarrhea: bool_to_f64(req.recent_diarrhea),
        muac_cm: req.muac_cm,
        muac_age_ratio: req.muac_cm.map(|m| m / (age_years + 1.0)),
    }
}

async fn assess(
    State(state): State<AppState>,
    headers: HeaderMap,
    SafeJson(req): SafeJson<AssessRequest>,
) -> Result<Json<AssessResponse>, ApiError> {
    verify_api_key(&state, &headers)?;
    let (age_months, age_years) = validate_physiological_bounds(&req)?;

    let muac_override: Option<&'static str> = match req.muac_cm {
        Some(m) if (6.0..60.0).contains(&age_months) => {
            if m < 11.5 {
                Some("SAM")
            } else if m < 12.5 {
                Some("MAM")
            } else {
                None
            }
        }
        _ => None,
    };

    let meta = &state.bundle.metadata;
    let feat_input = build_feature_input(&req, age_months, age_years);
    let aux = state
        .bundle
        .predict_auxiliary(&feat_input)
        .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "Screening inference failed."))?;
    let stunting_risk = aux.stunting_risk.map(|v| round_n(v, 4));
    let wasting_risk = aux.wasting_risk.map(|v| round_n(v, 4));
    let anaemia_risk = Some(round_n(aux.anaemia_risk, 4));

    let get_template = |k: &str| -> String {
        meta.guidance_templates
            .get(k)
            .cloned()
            .unwrap_or_else(|| meta.disclaimer.clone())
    };
    let get_risk_tier = |cls: &str| -> String {
        meta.who_to_risk_tier
            .get(cls)
            .cloned()
            .unwrap_or_else(|| "AT_RISK".to_string())
    };

    // Mode 1: Direct WHO Anthropometric Screening (weight_kg AND height_cm both provided)
    if let (Some(wt), Some(ht)) = (req.weight_kg, req.height_cm) {
        let bmi = wt / ((ht / 100.0).powi(2));
        let bmi_rounded = round_n(bmi, 2);
        let (who_status_direct, raw_z, ref_std_base) =
            state.who.classify_status(bmi, age_months, req.sex.as_str());
        let who_zscore = raw_z.map(|z| round_n(z, 3));
        let extra_zscores = state.who.compute_0_24m_extra_zscores(
            req.sex.as_str(),
            age_months,
            Some(wt),
            Some(ht),
            req.head_circumference_cm,
        );

        let (who_status, risk_tier, ref_std, guidance) = if let Some(ov) = muac_override {
            let tpl_key = format!("{ov}_OVERRIDE");
            (
                "Underweight".to_string(),
                "NEEDS_ASSESSMENT".to_string(),
                format!("{ref_std_base} + WHO MUAC {ov} Threshold"),
                get_template(&tpl_key),
            )
        } else {
            let tier = if who_status_direct == "Underweight"
                || who_status_direct == "Obese"
                || who_zscore.map(|z| z < -2.0 || z > 2.0).unwrap_or(false)
            {
                "NEEDS_ASSESSMENT".to_string()
            } else {
                get_risk_tier(who_status_direct)
            };
            (
                who_status_direct.to_string(),
                tier,
                ref_std_base.to_string(),
                get_template(who_status_direct),
            )
        };

        let mut ordered_probs = BTreeMap::new();
        for cls in &meta.who_classes {
            ordered_probs.insert(cls.clone(), if cls == &who_status { 1.0 } else { 0.0 });
        }

        return Ok(Json(AssessResponse {
            source: "WHO_DIRECT".to_string(),
            model_track: "direct_who".to_string(),
            predicted_bmi: bmi_rounded,
            bmi_interval_80pct: [bmi_rounded, bmi_rounded],
            metric_label: "Measured BMI (kg/m²)".to_string(),
            who_zscore,
            extra_zscores,
            who_status,
            risk_tier,
            confidence: 1.0,
            low_confidence_flag: false,
            class_probabilities: ordered_probs,
            reference_standard: ref_std,
            key_factors: build_key_factors(&req, age_months, muac_override, true),
            guidance,
            disclaimer: meta.disclaimer.clone(),
            stunting_risk,
            wasting_risk,
            anaemia_risk,
        }));
    }

    // Modes 2 & 3: Leak-free ML Tracks
    let track_name = if req.muac_cm.is_some() {
        "muac_assisted"
    } else {
        "standard"
    };

    let pred = state
        .bundle
        .predict_track(track_name, &feat_input)
        .map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "Screening inference failed."))?;

    let mut ordered_probs: BTreeMap<String, f64> = BTreeMap::new();
    if let Some(override_fn) = &state.test_status_override {
        let ov_probs = override_fn();
        for (cls, val) in meta.who_classes.iter().zip(ov_probs) {
            ordered_probs.insert(cls.clone(), round_n(val, 4));
        }
    } else {
        for cls in &meta.who_classes {
            let p = pred.class_probabilities.get(cls).copied().unwrap_or(0.0);
            ordered_probs.insert(cls.clone(), round_n(p, 4));
        }
    }

    let who_zscore = state
        .who
        .compute_bmifa_zscore(pred.predicted_bmi, age_months, req.sex.as_str())
        .map(|z| round_n(z, 3));
    let ref_std_base = reference_standard_for_age(age_months);

    let (who_status, risk_tier, confidence, low_confidence_flag, ref_std, guidance) =
        if let Some(ov) = muac_override {
            let tpl_key = format!("{ov}_OVERRIDE");
            (
                "Underweight".to_string(),
                "NEEDS_ASSESSMENT".to_string(),
                1.0,
                false,
                format!("{ref_std_base} + WHO MUAC {ov} Threshold"),
                get_template(&tpl_key),
            )
        } else {
            let mut best_cls = meta
                .who_classes
                .first()
                .cloned()
                .unwrap_or_else(|| "Normal".to_string());
            let mut best_score = f64::NEG_INFINITY;
            for cls in &meta.who_classes {
                let p = ordered_probs.get(cls).copied().unwrap_or(0.0);
                let mult = pred.class_multipliers.get(cls).copied().unwrap_or(1.0);
                let sc = p * mult;
                if sc > best_score {
                    best_score = sc;
                    best_cls = cls.clone();
                }
            }
            let conf = round_n(ordered_probs.get(&best_cls).copied().unwrap_or(0.0), 4);
            let low_conf = conf < meta.low_confidence_threshold;

            let (tier, guid) = if track_name == "standard" {
                if low_conf || best_cls == "Underweight" || best_cls == "Obese" {
                    ("AT_RISK".to_string(), get_template("ESTIMATE_ONLY"))
                } else {
                    (get_risk_tier(&best_cls), get_template(&best_cls))
                }
            } else if low_conf {
                ("AT_RISK".to_string(), get_template("LOW_CONFIDENCE"))
            } else {
                (get_risk_tier(&best_cls), get_template(&best_cls))
            };

            (best_cls, tier, conf, low_conf, ref_std_base.to_string(), guid)
        };

    Ok(Json(AssessResponse {
        source: "AI_MODEL".to_string(),
        model_track: track_name.to_string(),
        predicted_bmi: round_n(pred.predicted_bmi, 2),
        bmi_interval_80pct: [
            round_n(pred.bmi_interval_80pct[0], 2),
            round_n(pred.bmi_interval_80pct[1], 2),
        ],
        metric_label: "Estimated BMI (kg/m²)".to_string(),
        who_zscore,
        extra_zscores: None,
        who_status,
        risk_tier,
        confidence,
        low_confidence_flag,
        class_probabilities: ordered_probs,
        reference_standard: ref_std,
        key_factors: build_key_factors(&req, age_months, muac_override, false),
        guidance,
        disclaimer: meta.disclaimer.clone(),
        stunting_risk,
        wasting_risk,
        anaemia_risk,
    }))
}
