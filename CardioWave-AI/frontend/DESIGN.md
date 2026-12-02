---
name: SYNORA
description: Multimodal ECG Analysis Workbench with Calibrated Instrument Grid
colors:
  canvas: "#f6f7f5"
  surface: "#ffffff"
  surface-subtle: "#fbfcfb"
  surface-tinted: "#f0f4f3"
  shell: "#132a32"
  shell-dark: "#0c1d23"
  border-hairline: "#d8e0df"
  border-subtle: "#e6edea"
  text-primary: "#132a32"
  text-secondary: "#263c44"
  text-muted: "#3d525a"
  text-inverse: "#ffffff"
  accent-teal: "#054e4d"
  accent-teal-hover: "#033a39"
  accent-teal-soft: "#f0f7f6"
  accent-teal-bright: "#0d9488"
  status-norm: "#059669"
  status-norm-soft: "#ecfdf5"
  status-alert: "#dc2626"
  status-alert-soft: "#fef2f2"
  status-warning: "#d97706"
  status-warning-soft: "#fffbeb"
typography:
  ui-body:
    fontFamily: "Plus Jakarta Sans, system-ui, sans-serif"
    fontSize: "0.92rem"
    fontWeight: 400
    lineHeight: 1.55
  data-mono:
    fontFamily: "IBM Plex Mono, JetBrains Mono, monospace"
    fontSize: "0.85rem"
    fontWeight: 500
    lineHeight: 1.4
rounded:
  sm: "4px"
  md: "6px"
  lg: "8px"
  full: "9999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.accent-teal}"
    textColor: "{colors.text-inverse}"
    rounded: "{rounded.md}"
    padding: "9px 18px"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text-primary}"
    rounded: "{rounded.md}"
    padding: "9px 18px"
---

## Overview

SYNORA is an academic biomedical research workbench for 12-lead electrocardiogram (ECG) classification. The visual world is the **Calibrated Instrument Grid**: an unpretentious, high-density scientific layout informed by precision laboratory readouts and classical ECG recording paper. It replaces cluttered consumer-AI dashboard tropes (neon glow, purple gradients, nested cards) with hairline construction rules, tabular monospace figures, and a unified linear analysis workflow.

## Colors

- **Ground & Shell:** The canvas is an off-white mineral ground (`#f6f7f5`) anchored by a deep mineral-slate top bar (`#132a32`).
- **Hairlines:** Structural divisions use 1px slate hairlines (`#d8e0df`).
- **Accent Teal:** Precision teal (`#054e4d` text/border on light grounds, `#0d9488` for bright indicators) signals active states, verified inputs, and primary inference execution.
- **Semantic Triage:** Strict WCAG AA contrast (>=4.5:1). Normal sinus rhythm (`NORM`) uses clinical emerald (`#059669`); abnormal diagnostic findings (`CD`, `HYP`, `MI`, `STTC`) use high-visibility crimson (`#dc2626`).

## Typography

- **Interface & Prose:** `Plus Jakarta Sans` for clean, human-readable labels and instructional text.
- **Tabular Data & Measurements:** `IBM Plex Mono` with `font-variant-numeric: tabular-nums` for all millivolt scales, time intervals, per-class probabilities, cutoffs, and audit IDs. Numbers update in-place without column jitter.
- **No Kickers / Eyebrows:** Headings speak for themselves without decorative uppercase eyebrows above them.

## Layout

- **Root Introductory Page & Three Primary Destinations:** Root (`#/`) presents a concise overview and **Open Workbench** CTA; the top bar houses `Analysis` (the primary 6-stage workbench), `History` (SQLite audit trail), and `About` (architecture & Phase 5 benchmark).
- **Interactive Six-Stage Workflow Rail:** Stateful workflow machine (`pending`, `current`, `completed`, `blocked`, `error`, `processing`) across `01 Import`, `02 Validate`, `03 Review Signal`, `04 Analyze`, `05 Results`, and `06 Export PDF` with explicit prerequisite lock messages.
- **Unbroken Results Flow:** When inference finishes, results render in a continuous scrollable canvas below the signal reviewer, keeping the calibrated 12-lead waveform, probabilities, bilateral CWT scalogram/phasogram images, and PDF export accessible in one view.
- **Bilateral Modality Symmetry:** Scalogram (energy density) and Phasogram (instantaneous phase) feature maps sit side-by-side with equal visual weight.

## Elevation & Depth

- **Flat Precision:** Surfaces use flat borders and hairlines rather than multiple elevated cards.
- **No Nested Cards:** Secondary content (checklists, samples) uses unboxed grid layouts rather than nested bordered boxes.
- **Restrained Shadows:** Minimal offset blur (`0 1px 3px rgba(19, 42, 50, 0.06)`), never zero-offset glowing halos.

## Shapes

- Restrained corner radiuses: `4px` (sm) for pills and badges, `6px` (md) for controls, `8px` (lg) for outer panels.
- Signal viewing canvas and dropzone maintain orthogonal corners matching laboratory grid standards.

## Components

- **Header (56px):** Brand title `SYNORA`, 3 nav buttons, engine status pill.
- **Waveform Canvas:** Millimeter laboratory grid with 0.2s major divisions, lead selection buttons (`All 12 Leads` or `I`–`V6`), amplitude zoom controls (`+1.0 mV` scale).
- **Diagnostic Table:** Superclass name, Scalogram P, Phasogram P, 50:50 Fusion P with calibrated bar, validation cutoff, and binary decision badge.
- **Action Buttons:** Fixed-state primary execution triggers with integrated loading spinners.

## Do's and Don'ts

### Do
- Keep all quantitative probabilities formatted to fixed decimals with tabular figures.
- Use color strictly to convey clinical state or user action, not as ambient decoration.
- Preserve the mandatory research disclaimer on all analysis and reporting screens.
- Support keyboard navigation (`:focus-visible`) and reduced motion preferences.

### Don't
- Do not introduce cyan-on-dark neon glow, glassmorphism, or purple gradients.
- Do not nest cards inside other cards.
- Do not fragment the results workflow into separate disjoint tabs.
- Do not claim clinical validation or diagnostic certainty.
