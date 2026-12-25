# PoshanAI Rust Server — End-to-End Verification & Red-Team Security Audit

**Date:** 2026-12-25  
**Target:** `server/` (`poshanai-server v2.0.0`, `--release` build)  
**Test Environment:** Isolated localhost port with `POSHAN_API_KEY_SHA256` authentication enabled  

---

## Executive Summary

All **8 verification and red-team security suites** passed against the compiled Rust (`axum`) `--release` binary (`server/target/release/poshanai-server.exe`). Several pre-deployment security, concurrency, and startup issues caught during live testing were fixed and re-verified before final sign-off.

---

## Scorecard Summary

| Suite | Scope & Checks | Result | Key Observed Metrics |
|---|---|---|---|
| **1. Python-to-Rust ML Parity** | `cargo test --release` (`100` holdout vectors `<= 1e-5`) + live HTTP replay (`67` compatible cases), unseen regions, `"NoIllness"` vs `NaN`, Track 2 `muac_cm` monotonicity | **PASS** | `max_bmi_diff = 0.0`, `max_z_diff = 0.001`, `max_aux_diff = 0.0`, `muac_monotonic = true` |
| **2. Clinical & WHO Guardrails** | 6–59m SAM/MAM overrides (`11.2`, `11.49`, `11.5`, `12.49`, `12.5` cm), `direct_who` 16y (`14.53` BMI `NEEDS_ASSESSMENT`, `58 kg` `NORMAL`), `0–24m` `extra_zscores`, adult `who_zscore: null`, `< 0.55` `low_confidence_flag` | **PASS** | All override, z-score, adult-null, and confidence checks passed |
| **3. Input Validation & Fuzzing** | Boundary endpoints (`0–100y`, `0–60m`, MUAC, weight, height, HC), `17` OOD `422` cases, `11` malformed/NaN/Infinity/null/extra-field/SQLi/XSS/Unicode payloads | **PASS** | `6/6` boundary `200`, `17/17` OOD `422`, `10/10` malformed `400/422` JSON, `0` panics |
| **4. Android API Contract** | `/health`, `/community-patterns` (`4` clusters, `100%` filter sums), minimal v1 5-field `/assess`, `405` on wrong verbs, no `307` trailing-slash redirects | **PASS** | `who_lms_months_loaded = 229`, `runtime = "rust"`, `Content-Type: application/json` |
| **5. Red-Team Security & MITM** | HSTS/`nosniff`/`DENY`/`no-store` headers, strict CORS (`Allow-Credentials: false`), spoofed `Host`/`X-Forwarded-*`, auth bypass/duplicate/null-byte headers, path tricks (`//assess`, `/assess/`, `/%61ssess`, `/health/../assess`), `> 64 KB` -> `413`, deep JSON, Slowloris 5s drop, brute-force `429` rate limit, zero secret/PII/path leaks | **PASS** | `slowloris_dropped = true`, `healthy_during_slowloris_ms = 1.44`, `rate_limit_429 = true`, `0` log/error leaks, `0` `unsafe` |
| **6. Load & Render Free-Tier** | `--release` cold start, idle/post-load RSS, `6,000`-req mixed soak (`100` concurrency) + single-stream endpoint latencies | **PASS** | Cold start: **1,330.86 ms** (`< 2s`), Idle RSS: **58.38 MB**, Post-load RSS: **60.11 MB**, `6,000` reqs @ 100c: **71.7 RPS** (`p50=907.36 ms`, `p95=4240.15 ms`, `p99=6461.29 ms`, `0` 5xx, `0` non-200) |
| **7. Fault Injection & Resilience** | Missing/corrupt artifacts fail-fast, graceful shutdown mid-load (`CTRL_BREAK` / `SIGINT` / `SIGTERM`), concurrent `/health` + `/patterns` + 3 `/assess` tracks | **PASS** | Non-zero exit with `"Fatal startup error"`, `0` in-flight 5xx during shutdown, `"stopped cleanly"` |
| **8. Static Analysis & Supply Chain** | `cargo clippy --all-targets -- -D warnings`, `cargo test --release`, `cargo audit`, panic-safety grep (`unsafe`, `.unwrap()`, `.expect()`, unchecked indexing) | **PASS** | Clippy: **0 warnings**, Release tests: **13/13 passed**, `cargo audit`: **0 vulnerabilities across 81 dependencies**, `0` `unsafe`/`.unwrap()`/`.expect()` in `server/src/` |

---

## Single-Stream Endpoint Latencies (`--release`)

| Endpoint / Track | `p50` | `p95` |
|---|---:|---:|
| `GET /health` | 1.34 ms | 5.15 ms |
| `GET /community-patterns` | 1.52 ms | 5.59 ms |
| `POST /assess` (Track 1 `standard`) | 3.71 ms | 10.55 ms |
| `POST /assess` (Track 2 `muac_assisted`) | 3.27 ms | 9.22 ms |
| `POST /assess` (`direct_who`) | 1.75 ms | 6.88 ms |

---

## Security & Reliability Fixes Applied

1. **Hyper Slowloris Timer (`server/src/main.rs`)**: Added `.timer(TokioTimer::new())` alongside `.http1().header_read_timeout(Duration::from_secs(5))` to prevent Hyper runtime panics on incoming HTTP/1.1 connections and enforce 5-second stalled-header drops.
2. **Parallel Bundle Loading (`server/src/inference.rs`, `server/src/who.rs`)**: Replaced `serde_json::from_reader` with `std::fs::read` + `serde_json::from_slice` and loaded all 27 `.json.gz` LightGBM boosters across CPU cores via `std::thread::scope`, reducing cold-start latency from ~5.85s to **1.33s**.
3. **Pre-Body Auth Middleware & Keep-Alive Drain (`server/src/lib.rs`)**: Moved `verify_api_key` into `auth_middleware` before `SafeJson<AssessRequest>` extraction so unauthenticated `POST /assess` requests return `401`/`403`/`429` without probing JSON schema (`422`), and drained up to 4 KB of rejected request bodies to prevent TCP `RST` (`WinError 10053`) on keep-alive sockets.
4. **Transport, DoS & Rate-Limit Hardening (`server/src/lib.rs`)**:
   - Added `Strict-Transport-Security: max-age=31536000; includeSubDomains`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Cache-Control: no-store` on all responses.
   - Configured strict CORS (`allow_credentials(false)`).
   - Enforced `64 KB` `DefaultBodyLimit` + `SafeJson` sanitized JSON errors (`413` / `400` / `422`).
   - Rejected duplicate or control-character `X-API-Key` headers and enforced a sliding-window `429` rate limiter on repeated auth failures (`/health` exempt).
   - Added graceful `SIGINT`/`SIGTERM`/Windows `ctrl_break` connection draining.
5. **Panic-Safety Guards (`server/src/inference.rs`, `server/src/who.rs`, `server/src/lib.rs`)**: Added load-time `split_feature` bounds checks, `NaN`/underflow guards in `interp_isotonic`, safe `.get(...)` lookups replacing unchecked slice/map indexing, and division-by-zero guards in WHO LMS Z-scores.
