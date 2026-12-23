---
name: "PoshanAI"
description: "Minimal Material 3 Android design system for PoshanAI, a community nutrition assessment app built for frontline health workers."
---

## Overview

PoshanAI is a calm, high-contrast Material 3 Android design system tailored for community health workers conducting rapid child and maternal nutrition assessments in field settings. The visual language prioritizes effortless legibility under bright outdoor light, generous tap targets, and uncluttered card-based hierarchy.

- **Style:** Minimal Material 3 (clean off-white ground, elevated white cards, tonal surface layering, and high-contrast deep leaf green accents).
- **Audience:** Frontline community health workers (ASHAs, ANMs, nutrition coordinators) who need fast, reliable one-handed entry and immediate, unambiguous risk guidance.

## Colors

The palette pairs a clean off-white canvas (`#F8FAF9`) with crisp white elevated cards (`#FFFFFF`) and a grounded **Deep Leaf Green** (`#1B6B4F`) primary color for primary actions, active navigation states, and selected pills. Status indicators use high-contrast semantic containers, including a soft amber container for "At Risk" nutrition alerts.

- **Deep Leaf Green (`#1B6B4F`):** Primary interactive color for CTAs, active chips, and selected tabs.
- **Off-White Ground (`#F8FAF9`):** Calm, low-glare background that lets white cards separate cleanly without heavy borders.
- **Soft Amber (`#FEF3C7` / `#78350F`):** Semantic warning badge for "At Risk" status, paired with dark amber text for strong legibility.

```yaml
colors:
  deep-leaf-green: "#1B6B4F"
  off-white-ground: "#F8FAF9"
  warning-container: "#FEF3C7"
  on-warning-container: "#78350F"
  success-container: "#D9F8E6"
  on-success-container: "#052016"
  light:
    primary: "#1B6B4F"
    on-primary: "#FFFFFF"
    primary-container: "#CBEAD8"
    on-primary-container: "#002115"
    secondary: "#496457"
    on-secondary: "#FFFFFF"
    secondary-container: "#D9F8E6"
    on-secondary-container: "#1B352A"
    tertiary: "#743331"
    on-tertiary: "#FFFFFF"
    tertiary-container: "#FFDAD7"
    on-tertiary-container: "#3B0809"
    error: "#BA1A1A"
    on-error: "#FFFFFF"
    error-container: "#FFDAD6"
    on-error-container: "#410002"
    background: "#F8FAF9"
    on-background: "#181C1A"
    surface: "#F8FAF9"
    surface-dim: "#D8DBD7"
    surface-bright: "#FFFFFF"
    surface-container-lowest: "#FFFFFF"
    surface-container-low: "#F1F4F0"
    surface-container: "#ECEFEA"
    surface-container-high: "#E6E9E5"
    surface-container-highest: "#E0E3DF"
    on-surface: "#181C1A"
    surface-variant: "#DAE5DD"
    on-surface-variant: "#3F4943"
    outline: "#6F7973"
    outline-variant: "#BEC9C2"
  dark:
    primary: "#8AD6B3"
    on-primary: "#003826"
    primary-container: "#1B6B4F"
    on-primary-container: "#A6F2CF"
    secondary: "#AFCDBD"
    on-secondary: "#1B352A"
    secondary-container: "#314C40"
    on-secondary-container: "#CBEAD8"
    tertiary: "#FFB3AF"
    on-tertiary: "#571D1C"
    tertiary-container: "#733331"
    on-tertiary-container: "#FFDAD7"
    error: "#FFB4AB"
    on-error: "#690005"
    error-container: "#93000A"
    on-error-container: "#FFDAD6"
    background: "#101412"
    on-background: "#E0E3DF"
    surface: "#101412"
    surface-dim: "#101412"
    surface-bright: "#363A37"
    surface-container-lowest: "#0B0F0D"
    surface-container-low: "#181C1A"
    surface-container: "#1C201E"
    surface-container-high: "#272B28"
    surface-container-highest: "#323633"
    on-surface: "#E0E3DF"
    surface-variant: "#3F4943"
    on-surface-variant: "#BEC9C2"
    outline: "#89938C"
    outline-variant: "#3F4943"
```

## Typography

PoshanAI uses **Poppins** for clean, approachable headlines and key numeric metrics, paired with **PT Sans** for high-legibility form labels, guidance copy, and controls, and **Source Code Pro** for standardized reference codes.

```yaml
typography:
  display-lg:
    fontFamily: "Poppins"
    fontSize: 40px
    fontWeight: 700
    lineHeight: 44px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Poppins"
    fontSize: 32px
    fontWeight: 700
    lineHeight: 36px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Poppins"
    fontSize: 28px
    fontWeight: 600
    lineHeight: 34px
    letterSpacing: -0.2px
  headline-lg-mobile:
    fontFamily: "Poppins"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.15px
  title-lg:
    fontFamily: "Poppins"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: 0px
  title-md:
    fontFamily: "Poppins"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 22px
    letterSpacing: 0px
  body-lg:
    fontFamily: "PT Sans"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 24px
    letterSpacing: 0px
  body-md:
    fontFamily: "PT Sans"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0.1px
  body-sm:
    fontFamily: "PT Sans"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 16px
    letterSpacing: 0.2px
  label-lg:
    fontFamily: "PT Sans"
    fontSize: 15px
    fontWeight: 700
    lineHeight: 20px
    letterSpacing: 0.1px
  label-md:
    fontFamily: "PT Sans"
    fontSize: 13px
    fontWeight: 700
    lineHeight: 18px
    letterSpacing: 0.2px
  label-sm:
    fontFamily: "PT Sans"
    fontSize: 12px
    fontWeight: 700
    lineHeight: 16px
    letterSpacing: 0.3px
  mono-sm:
    fontFamily: "Source Code Pro"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
```

## Layout & Spacing

Mobile-first single-column layout (`390px` Android viewport) built on an 8px spacing rhythm with a 4px half-step for compact inner padding. Screen content uses `16px` horizontal page margins, `16px` vertical gaps between cards, and generous `48px` minimum tap-target heights on all interactive controls.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 12px
  gutter-lg: 16px
  gutter-xl: 20px
  gutter-2xl: 24px
  page-margin: 16px
  section: 24px
```

## Elevation & Depth

PoshanAI uses **Tonal Layering** paired with subtle hairline borders (`outline-variant` at low visual weight) and soft ambient elevation on primary white cards (`surface-container-lowest`) resting over the `#F8FAF9` off-white ground. Avoid heavy drop shadows or frosted-glass blurs so text stays crisp in outdoor conditions.

## Shapes

Material 3 rounded geometry softens the clinical feel while keeping touch targets unmistakable: `20px`–`24px` (`xl`) for primary cards, `14px`–`16px` (`lg`) for form inputs and selectors, and `9999px` (`full`) for pill buttons, quick-select chips, and status badges.

```yaml
rounded:
  sm: 8px
  DEFAULT: 12px
  md: 14px
  lg: 16px
  xl: 24px
  full: 9999px
```

## Motion & Micro-interaction

Interactions feel immediate and tactile. Chip selections, unit toggles, and button presses respond in `100ms` with `ease-out`, while result cards and sheet transitions settle smoothly in `220ms` using Material's standard decelerate curve.

```yaml
motion:
  state-change:
    duration: 100ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  surface-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

- **Tone of voice:** Clear, supportive, and direct. No medical jargon where plain language works ("At Risk", "Suggested: Nutrition education & follow-up check").
- **Capitalisation:** Title Case for screen titles and primary button labels ("Quick Assessment", "Check Status"); sentence case for guidance strips and helper captions.
- **Numbers & units:** Always pair numeric metrics with their unit or standard reference (`16.4`, `Estimated BMI`, `Ref: WHO Standard`) and use `tabular-nums` for alignment.

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Chip** → `@components/chip.html` — `chip-action`, `chip-input`, `chip-with-icon`
- **Input Field** → `@components/input-field.html` — `input-field-text`, `input-field-icon`
- **Typography** → `@components/typography.html` — `typography-display`, `typography-body`, `typography-label`
