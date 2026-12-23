# Project PoshanAI — Build & Design Rules

## Architecture
- Monorepo with Python ML + FastAPI (`backend/`) and Native Kotlin + Jetpack Compose (`android/`).
- Follow exact design tokens, typography, and 3-screen layout from `design/poshanai_design_system.md`, `design/index.html`, and `design/style.css` (Primary: #1B6B4F, Background: #F8FAF9, 48dp+ tap targets).

## Lightweight Android Constraints
- Zero heavy charting or networking frameworks.
- Use OkHttp + built-in `org.json` for `POST /assess`.
- Load Member 3's community patterns offline from `android/app/src/main/assets/community_patterns.json`.
- Keep min/target SDK modern, enable R8 minification (`isMinifyEnabled = true`) for release builds.

## Domain & Safety Guardrails
- Always display the documented reference standard used (e.g., WHO Growth Standards / BMI cutoffs) alongside status badges.
- Never frame outputs as individual medical diagnoses; keep guidance focused on nutrition education, programme planning, and referral for further assessment.
- Fix known prototype bugs during port: align age min/max between months & years with inline validation, show subgroup-accurate shares on Community filters, and keep session history strictly anonymized.