"""SAFEGUARD AI – Operational Streamlit Console. Runs the same service layer as the FastAPI backend."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agents.escalation_agent import ReviewError
from backend.schemas.models import DISCLAIMER, AssessRequest, AssessResponse, ReviewDecisionRequest
from backend.services import MockModeUnavailable, Services

st.set_page_config(
    page_title="SAFEGUARD AI | Safety Operations Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme Presets ----------
THEMES: dict[str, dict[str, Any]] = {
    "Clinical Light": {
        "is_dark": False,
        "bg": "#f8fafc",
        "surface": "#ffffff",
        "surface_alt": "#f8fafc",
        "sidebar_bg": "#0b1120",
        "sidebar_border": "#1e293b",
        "sidebar_active": "#1e293b",
        "text": "#0f172a",
        "text_secondary": "#334155",
        "text_muted": "#64748b",
        "border": "#e2e8f0",
        "border_strong": "#cbd5e1",
        "primary_btn": "#0f172a",
        "primary_btn_hover": "#1e293b",
        "accent": "#2563eb",
        "boundary_bg": "#f0f7ff",
        "boundary_border": "#bae6fd",
        "boundary_title": "#0369a1",
        "boundary_text": "#0c4a6e",
        "pill_bg": "#f0fdf4",
        "pill_border": "#bbf7d0",
        "pill_text": "#166534",
        "chip_bg": "#f1f5f9",
        "chip_text": "#334155",
        "trace_bg": "#eff6ff",
        "trace_text": "#1d4ed8",
        "trace_border": "#bfdbfe",
    },
    "Midnight Dark": {
        "is_dark": True,
        "bg": "#0b1120",
        "surface": "#111827",
        "surface_alt": "#1a2333",
        "sidebar_bg": "#060a14",
        "sidebar_border": "#1e293b",
        "sidebar_active": "#1e293b",
        "text": "#f1f5f9",
        "text_secondary": "#cbd5e1",
        "text_muted": "#94a3b8",
        "border": "#1f2937",
        "border_strong": "#334155",
        "primary_btn": "#2563eb",
        "primary_btn_hover": "#1d4ed8",
        "accent": "#38bdf8",
        "boundary_bg": "#0f2238",
        "boundary_border": "#1d4ed8",
        "boundary_title": "#7dd3fc",
        "boundary_text": "#bae6fd",
        "pill_bg": "#052e16",
        "pill_border": "#166534",
        "pill_text": "#6ee7b7",
        "chip_bg": "#1e293b",
        "chip_text": "#e2e8f0",
        "trace_bg": "#172554",
        "trace_text": "#93c5fd",
        "trace_border": "#1e40af",
    },
    "Ocean Teal": {
        "is_dark": False,
        "bg": "#f2f9f8",
        "surface": "#ffffff",
        "surface_alt": "#f0fdfa",
        "sidebar_bg": "#092329",
        "sidebar_border": "#134e4a",
        "sidebar_active": "#115e59",
        "text": "#0f172a",
        "text_secondary": "#1e3a3a",
        "text_muted": "#527173",
        "border": "#d5ebe7",
        "border_strong": "#99d5cc",
        "primary_btn": "#0f766e",
        "primary_btn_hover": "#115e59",
        "accent": "#0d9488",
        "boundary_bg": "#ecfeff",
        "boundary_border": "#a5f3fc",
        "boundary_title": "#0e7490",
        "boundary_text": "#155e75",
        "pill_bg": "#ecfdf5",
        "pill_border": "#a7f3d0",
        "pill_text": "#065f46",
        "chip_bg": "#e6f4f1",
        "chip_text": "#115e59",
        "trace_bg": "#ccfbf1",
        "trace_text": "#0f766e",
        "trace_border": "#99f6e4",
    },
    "Royal Indigo": {
        "is_dark": False,
        "bg": "#f5f6fb",
        "surface": "#ffffff",
        "surface_alt": "#f8f9fe",
        "sidebar_bg": "#11142b",
        "sidebar_border": "#262b52",
        "sidebar_active": "#272d59",
        "text": "#111827",
        "text_secondary": "#374151",
        "text_muted": "#6b7280",
        "border": "#e3e6f3",
        "border_strong": "#c7cde8",
        "primary_btn": "#4338ca",
        "primary_btn_hover": "#3730a3",
        "accent": "#4f46e5",
        "boundary_bg": "#eef2ff",
        "boundary_border": "#c7d2fe",
        "boundary_title": "#3730a3",
        "boundary_text": "#312e81",
        "pill_bg": "#ecfdf5",
        "pill_border": "#bbf7d0",
        "pill_text": "#166534",
        "chip_bg": "#eef2ff",
        "chip_text": "#3730a3",
        "trace_bg": "#e0e7ff",
        "trace_text": "#3730a3",
        "trace_border": "#c7d2fe",
    },
}

LEVEL_STYLES: dict[str, dict[str, str]] = {
    "LOW": {"fg": "#065f46", "bg": "#ecfdf5", "border": "#a7f3d0", "solid": "#10b981"},
    "MODERATE": {"fg": "#92400e", "bg": "#fffbeb", "border": "#fde68a", "solid": "#f59e0b"},
    "HIGH": {"fg": "#9a3412", "bg": "#fff7ed", "border": "#fed7aa", "solid": "#f97316"},
    "CRITICAL": {"fg": "#991b1b", "bg": "#fef2f2", "border": "#fecaca", "solid": "#ef4444"},
}

PAGE_META: dict[str, dict[str, str]] = {
    "Dashboard": {
        "heading": "Operational Dashboard",
        "subtitle": "Safety Triage Workspace — Run synthetic scenario assessments, inspect governing SOPs, and monitor case activity.",
    },
    "Risk Analysis": {
        "heading": "Risk Analysis",
        "subtitle": "Deep-dive inspection of detected safety signals, rule overrides, advisory scoring, and SOP grounding.",
    },
    "Human Review": {
        "heading": "Human Review",
        "subtitle": "Mandatory human-in-the-loop review queue for escalated cases requiring reviewer disposition.",
    },
    "Audit Logs": {
        "heading": "Audit Logs",
        "subtitle": "Append-only decision audit trail across all pipeline agents (privacy-preserving, no raw PII).",
    },
    "Test Scenarios": {
        "heading": "Test Scenarios & SOP Explorer",
        "subtitle": "Inspect all 10 validation scenarios with their governing SOPs and execute automated routing checks.",
    },
}

PAGES = list(PAGE_META.keys())


def get_active_theme() -> dict[str, Any]:
    name = st.session_state.get("ui_theme", "Clinical Light")
    return THEMES.get(name, THEMES["Clinical Light"])


def inject_styles(t: dict[str, Any]) -> None:
    dark_overrides = ""
    if t["is_dark"]:
        dark_overrides = f"""
        header[data-testid="stHeader"] {{
            background: {t['bg']};
        }}
        [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
        [data-testid="stMain"] h4, [data-testid="stMain"] h5,
        [data-testid="stMain"] label, [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCheckbox"] label span {{
            color: {t['text']} !important;
        }}
        [data-testid="stMain"] [data-baseweb="input"] input,
        [data-testid="stMain"] [data-baseweb="textarea"] textarea,
        [data-testid="stMain"] [data-baseweb="select"] > div,
        [data-testid="stMain"] [data-baseweb="select"] > div > div {{
            background-color: {t['surface_alt']} !important;
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
            border-color: {t['border_strong']} !important;
        }}
        [data-testid="stMain"] [data-baseweb="select"] svg {{
            fill: {t['text_muted']} !important;
        }}
        [data-testid="stMain"] [data-testid="stExpander"] {{
            background-color: {t['surface']} !important;
            border-color: {t['border']} !important;
        }}
        [data-testid="stMain"] [data-testid="stExpander"] summary,
        [data-testid="stMain"] [data-testid="stExpander"] summary p {{
            color: {t['text']} !important;
        }}
        [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {t['surface']};
            border-color: {t['border']} !important;
        }}
        [data-testid="stMain"] button[kind="secondary"] {{
            background-color: {t['surface_alt']} !important;
            color: {t['text']} !important;
            border-color: {t['border_strong']} !important;
        }}
        [data-testid="stMain"] [data-baseweb="tab"] {{
            color: {t['text_muted']} !important;
        }}
        [data-testid="stMain"] [data-baseweb="tab"][aria-selected="true"] {{
            color: {t['accent']} !important;
        }}
        """

    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, sans-serif;
            color: {t['text']};
        }}
        .stApp {{
            background-color: {t['bg']};
        }}
        .block-container {{
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1400px;
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: {t['sidebar_bg']};
            border-right: 1px solid {t['sidebar_border']};
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] label p {{
            color: #94a3b8;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: rgba(148, 163, 184, 0.16);
            margin: 0.85rem 0;
        }}
        [data-testid="stSidebar"] [data-baseweb="select"],
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="select"] > div > div {{
            background-color: #1e293b !important;
            border-color: rgba(148, 163, 184, 0.35) !important;
            color: #f8fafc !important;
        }}
        [data-testid="stSidebar"] [data-baseweb="select"] span,
        [data-testid="stSidebar"] [data-baseweb="select"] div,
        [data-testid="stSidebar"] [data-baseweb="select"] input {{
            color: #f8fafc !important;
            -webkit-text-fill-color: #f8fafc !important;
        }}
        [data-testid="stSidebar"] [data-baseweb="select"] svg {{
            fill: #cbd5e1 !important;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 0.25rem;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{
            background: transparent;
            border-radius: 8px;
            padding: 0.5rem 0.75rem;
            border: 1px solid transparent;
            transition: background 0.15s ease;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: rgba(255, 255, 255, 0.06);
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label p {{
            color: #94a3b8 !important;
            font-weight: 500;
            font-size: 0.92rem;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background: {t['sidebar_active']};
            border: 1px solid rgba(148, 163, 184, 0.24);
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
            color: #f8fafc !important;
            font-weight: 600;
        }}
        [data-testid="stSidebar"] button {{
            background: transparent;
            color: #e2e8f0 !important;
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 8px;
            font-weight: 600;
            width: 100%;
        }}
        [data-testid="stSidebar"] button:hover {{
            background: rgba(255, 255, 255, 0.08);
            border-color: rgba(226, 232, 240, 0.5);
        }}
        [data-testid="stSidebar"] button * {{
            color: #e2e8f0 !important;
        }}

        /* Sidebar brand */
        .sg-side-brand {{
            padding: 0.35rem 0.15rem 0.6rem 0.15rem;
        }}
        .sg-side-title {{
            font-size: 1.25rem;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.01em;
            margin: 0;
        }}
        .sg-side-user {{
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            margin-bottom: 0.65rem;
        }}
        .sg-side-user-name {{
            font-size: 0.85rem;
            font-weight: 600;
            color: #f8fafc;
        }}
        .sg-side-user-role {{
            display: inline-block;
            margin-top: 0.35rem;
            background: rgba(16, 185, 129, 0.16);
            color: #6ee7b7;
            border: 1px solid rgba(16, 185, 129, 0.35);
            font-size: 0.7rem;
            font-weight: 600;
            padding: 0.12rem 0.5rem;
            border-radius: 6px;
        }}

        /* Top utility bar & page header */
        .sg-topbar {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 0.55rem 1rem;
            margin-bottom: 1.1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            font-size: 0.82rem;
        }}
        .sg-topbar-left {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.6rem;
            color: {t['text_muted']};
        }}
        .sg-topbar-left strong {{
            color: {t['text']};
            font-weight: 700;
        }}
        .sg-topbar-pill {{
            background: {t['pill_bg']};
            color: {t['pill_text']};
            border: 1px solid {t['pill_border']};
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.2rem 0.7rem;
            border-radius: 999px;
        }}
        .sg-page-title {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {t['text']};
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.2;
        }}
        .sg-page-sub {{
            font-size: 0.9rem;
            color: {t['text_muted']};
            margin: 0.3rem 0 0.95rem 0;
        }}

        /* Governance callout */
        .sg-boundary {{
            background: {t['boundary_bg']};
            border: 1px solid {t['boundary_border']};
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 1.2rem;
        }}
        .sg-boundary-title {{
            font-size: 0.88rem;
            font-weight: 700;
            color: {t['boundary_title']};
            margin-bottom: 0.25rem;
        }}
        .sg-boundary-body {{
            font-size: 0.83rem;
            color: {t['boundary_text']};
            line-height: 1.45;
        }}

        /* 4-Column SaaS KPI Cards */
        .sg-kpi-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
        }}
        .sg-kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
        }}
        .sg-kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: {t['text_muted']};
        }}
        .sg-kpi-icon {{
            font-size: 0.95rem;
            color: {t['text_muted']};
        }}
        .sg-kpi-val {{
            font-size: 1.85rem;
            font-weight: 700;
            color: {t['text']};
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.35rem;
        }}
        .sg-kpi-sub {{
            font-size: 0.78rem;
            color: {t['text_muted']};
        }}

        /* Streamlit native metrics */
        [data-testid="stMetric"] {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        [data-testid="stMetricLabel"] {{
            font-size: 0.76rem !important;
            font-weight: 700 !important;
            color: {t['text_muted']} !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            color: {t['text']} !important;
            font-variant-numeric: tabular-nums;
        }}

        /* White card shells & dashed empty state */
        .sg-shell {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .sg-shell-title {{
            font-size: 1rem;
            font-weight: 700;
            color: {t['text']};
            margin: 0;
        }}
        .sg-shell-sub {{
            font-size: 0.82rem;
            color: {t['text_muted']};
            margin: 0.15rem 0 0.85rem 0;
        }}
        .sg-empty {{
            background: {t['surface_alt']};
            border: 1px dashed {t['border_strong']};
            border-radius: 10px;
            padding: 1.6rem 1rem;
            text-align: center;
            color: {t['text_muted']};
            font-size: 0.85rem;
        }}
        .sg-empty strong {{
            display: block;
            color: {t['text_secondary']};
            font-size: 0.94rem;
            margin-bottom: 0.25rem;
        }}

        /* Badges, Chips, Cards */
        .sg-badge {{
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            letter-spacing: 0.03em;
            vertical-align: middle;
        }}
        .sg-chip {{
            display: inline-block;
            background: {t['chip_bg']};
            color: {t['chip_text']};
            border: 1px solid {t['border']};
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.16rem 0.55rem;
            border-radius: 6px;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        }}
        .sg-panel {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            color: {t['text']};
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .sg-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-left: 4px solid {t['accent']};
            border-radius: 10px;
            padding: 0.8rem 1rem;
            margin: 0.45rem 0;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
        }}
        .sg-card-title {{
            font-weight: 700;
            color: {t['text']};
            font-size: 0.92rem;
        }}
        .sg-card-meta {{
            font-size: 0.82rem;
            color: {t['text_muted']};
            margin-top: 0.3rem;
            line-height: 1.5;
        }}
        .sg-sop-section {{
            background: {t['surface_alt']};
            border: 1px solid {t['border']};
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            margin-top: 0.45rem;
        }}
        .sg-sop-sec-head {{
            font-size: 0.82rem;
            font-weight: 700;
            color: {t['text']};
            margin-bottom: 0.2rem;
        }}
        .sg-sop-sec-body {{
            font-size: 0.82rem;
            color: {t['text_secondary']};
            line-height: 1.5;
        }}
        .sg-response-box {{
            background: {t['surface_alt']};
            border: 1px solid {t['border_strong']};
            border-left: 4px solid {t['accent']};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            color: {t['text']};
            font-size: 0.94rem;
            line-height: 1.6;
            margin-bottom: 0.75rem;
        }}
        .sg-resource-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 10px;
            padding: 0.7rem 0.95rem;
            margin-bottom: 0.45rem;
        }}

        /* Pipeline stepper */
        .sg-trace {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.35rem;
            margin: 0.5rem 0 0.9rem 0;
        }}
        .sg-trace-step {{
            background: {t['trace_bg']};
            color: {t['trace_text']};
            border: 1px solid {t['trace_border']};
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.22rem 0.6rem;
            border-radius: 6px;
        }}
        .sg-trace-arrow {{
            color: {t['text_muted']};
            font-size: 0.8rem;
            font-weight: 700;
        }}

        /* Primary button */
        button[kind="primary"] {{
            background-color: {t['primary_btn']} !important;
            border-color: {t['primary_btn']} !important;
            color: #ffffff !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}
        button[kind="primary"]:hover {{
            background-color: {t['primary_btn_hover']} !important;
            border-color: {t['primary_btn_hover']} !important;
        }}

        [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 1px solid {t['border']};
        }}
        [data-baseweb="tab"] {{
            font-weight: 600;
            font-size: 0.9rem;
            padding: 0.5rem 0.9rem;
        }}

        {dark_overrides}

        @media (max-width: 700px) {{
            .block-container {{ padding: 0.8rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_services() -> Services:
    return Services()


@st.cache_data
def load_sop_catalog(sop_dir: str) -> dict[str, dict[str, Any]]:
    """Parse all SOP markdown files into structured metadata and sections."""
    catalog: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(sop_dir).glob("SOP-*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = path.stem
        sections: list[dict[str, str]] = []
        cur_head = ""
        cur_body: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
            elif stripped.startswith("## "):
                if cur_head:
                    sections.append({"heading": cur_head, "body": " ".join(cur_body).strip()})
                cur_head = stripped[3:].strip()
                cur_body = []
            elif stripped.startswith(">"):
                continue
            elif stripped:
                cur_body.append(stripped)
        if cur_head:
            sections.append({"heading": cur_head, "body": " ".join(cur_body).strip()})
        sop_id = path.stem.split("_")[0]
        catalog[sop_id] = {
            "id": sop_id,
            "filename": path.name,
            "title": title,
            "sections": sections,
        }
    return catalog


def governing_sop_ids_for_scenario(sc: dict[str, Any]) -> list[str]:
    """Return ordered SOP IDs governing a given scenario based on workflow level & rules."""
    level = sc["expected_level"]
    msg_lower = sc["message"].lower()
    ordered: list[str] = []
    if level == "CRITICAL":
        ordered.extend(["SOP-005", "SOP-003", "SOP-004"])
    elif level == "HIGH":
        ordered.extend(["SOP-003", "SOP-004", "SOP-002"])
    elif level == "MODERATE":
        ordered.extend(["SOP-003", "SOP-004", "SOP-002"])
        if "breathe" in msg_lower or "heart" in msg_lower or "panic" in msg_lower:
            ordered.append("SOP-005")
    else:
        ordered.extend(["SOP-002", "SOP-003"])
    for core in ("SOP-001", "SOP-006", "SOP-007"):
        if core not in ordered:
            ordered.append(core)
    return ordered


THEME = get_active_theme()
inject_styles(THEME)
svc = get_services()
SOP_CATALOG = load_sop_catalog(svc.settings.sop_dir)


def badge(level: str) -> str:
    style = LEVEL_STYLES.get(level, {"fg": "#334155", "bg": "#f1f5f9", "border": "#cbd5e1"})
    safe_level = html.escape(level)
    return (
        f"<span class='sg-badge' style='color:{style['fg']};background:{style['bg']};"
        f"border:1px solid {style['border']}'>{safe_level}</span>"
    )


def chip(text: str) -> str:
    return f"<span class='sg-chip'>{html.escape(text)}</span>"


def banner(page_key: str) -> None:
    meta = PAGE_META.get(page_key, {"heading": page_key, "subtitle": "SAFEGUARD AI Operations Console"})
    sop_count = len(SOP_CATALOG)
    st.markdown(
        f"""
        <div class='sg-topbar'>
            <div class='sg-topbar-left'>
                <strong>AI-Assisted Safety Triage · Mandatory Human Review</strong>
                <span>|</span>
                <span>Synthetic Demonstration Data Only · Non-Clinical Boundary</span>
            </div>
            <span class='sg-topbar-pill'>Active SOP Corpus: {sop_count} Policies</span>
        </div>
        <div class='sg-page-title'>{html.escape(meta['heading'])}</div>
        <div class='sg-page-sub'>{html.escape(meta['subtitle'])}</div>
        <div class='sg-boundary'>
            <div class='sg-boundary-title'>ⓘ Procedural & Safety Governance Boundary</div>
            <div class='sg-boundary-body'>{html.escape(DISCLAIMER)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------- Sidebar Navigation ----------
with st.sidebar:
    st.markdown(
        """
        <div class='sg-side-brand'>
            <div class='sg-side-title'>SAFEGUARD AI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.markdown("---")


def case_options() -> dict[str, str]:
    return {
        f"{c['case_id']} · {c['risk_level']} · {c['scenario_id'] or 'custom'}": c["case_id"]
        for c in svc.db.list_cases(100)
    }


def render_scenario_sop_details(sc: dict[str, Any]) -> None:
    """Render detailed scenario specification and its governing SOP documents."""
    lvl = sc["expected_level"]
    review_label = "Mandatory Human Review" if sc["expected_requires_review"] else "Self-Serve Support (No Review)"

    st.markdown(
        f"""
        <div class='sg-shell'>
            <div style='display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.6rem;margin-bottom:0.6rem;'>
                <div>
                    <div class='sg-shell-title'>{html.escape(sc['id'])} — {html.escape(sc['name'])}</div>
                    <div class='sg-shell-sub' style='margin-bottom:0;'>{html.escape(sc.get('note', ''))}</div>
                </div>
                <div style='display:flex;gap:0.4rem;flex-wrap:wrap;align-items:center;'>
                    {badge(lvl)}
                    {chip(sc['expected_workflow'])}
                    {chip(review_label)}
                </div>
            </div>
            <div class='sg-response-box' style='margin-bottom:0;'>
                <div style='font-size:0.74rem;font-weight:700;text-transform:uppercase;color:{THEME['text_muted']};margin-bottom:0.25rem;'>Scenario Synthetic Prompt</div>
                {html.escape(sc['message'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sop_ids = governing_sop_ids_for_scenario(sc)
    rag_refs = svc.retriever.search(f"{sc['expected_level']} {sc['expected_workflow']} {sc['message']}", k=3)
    rag_by_file = {r.source: r for r in rag_refs}

    st.markdown("##### Governing SOPs & Detailed Procedures for Selected Scenario")
    if rag_refs:
        st.caption(
            "Top RAG-retrieved SOP matches: "
            + " · ".join(f"`{r.source}` (§{r.section}, score {r.score})" for r in rag_refs)
        )

    for sid in sop_ids:
        doc = SOP_CATALOG.get(sid)
        if not doc:
            continue
        rag_match = rag_by_file.get(doc["filename"])
        match_tag = f" · RAG Match (score {rag_match.score})" if rag_match else ""
        with st.expander(f"{doc['title']} ({doc['filename']}){match_tag}", expanded=(sid == sop_ids[0])):
            for sec in doc["sections"]:
                st.markdown(
                    f"""
                    <div class='sg-sop-section'>
                        <div class='sg-sop-sec-head'>§{html.escape(sec['heading'])}</div>
                        <div class='sg-sop-sec-body'>{html.escape(sec['body'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ---------- Pages ----------
def page_dashboard() -> None:
    banner("Dashboard")
    kpi_slot = st.empty()

    st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            "<div class='sg-shell-title'>New Safety Assessment</div>"
            "<div class='sg-shell-sub'>Select one of the 10 synthetic scenarios (to inspect its details & SOPs) or enter a custom message.</div>",
            unsafe_allow_html=True,
        )

        scenarios = svc.scenarios()
        names = ["Custom message"] + [f"{s['id']} – {s['name']}" for s in scenarios]

        def _fill() -> None:
            sel = st.session_state["scenario_sel"]
            st.session_state["msg"] = "" if sel == names[0] else scenarios[names.index(sel) - 1]["message"]

        c1, c2 = st.columns([2.35, 1], gap="large")
        with c1:
            st.selectbox("Predefined Scenario or Custom Input", names, key="scenario_sel", on_change=_fill)
            st.text_area(
                "Simulated message (synthetic only – do not enter real personal information)",
                key="msg",
                height=135,
                max_chars=2000,
                placeholder="Select a scenario above or type a synthetic test message...",
            )
            context = st.text_input(
                "Optional situational context (short)",
                max_chars=500,
                placeholder="e.g., Simulated university helpline intake",
            )
        with c2:
            with st.container(border=True):
                st.markdown("**Pipeline Controls**")
                consent = st.checkbox("Consent to human review", value=True)
                st.caption("Privacy guardrail: PII is redacted in-memory; only message hashes and metadata are persisted.")
                run = st.button("Run Assessment", type="primary", use_container_width=True)

        selected_name = st.session_state.get("scenario_sel", names[0])
        if selected_name != names[0]:
            sc_obj = scenarios[names.index(selected_name) - 1]
            st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
            render_scenario_sop_details(sc_obj)

    assessment_res: AssessResponse | None = None
    if run:
        if not st.session_state.get("msg", "").strip():
            st.warning("Enter a synthetic message or select a scenario before running the assessment.")
        else:
            sel = st.session_state["scenario_sel"]
            sid = None if sel == names[0] else sel.split(" – ")[0]
            try:
                with st.spinner("Running multi-agent safety workflow..."):
                    assessment_res = svc.assess(
                        AssessRequest(
                            message=st.session_state["msg"],
                            context=context or None,
                            consent_to_review=consent,
                            scenario_id=sid,
                        )
                    )
                st.session_state["last_case"] = assessment_res.case_id
            except MockModeUnavailable as exc:
                st.error(str(exc))

    s = svc.db.stats()
    high_crit = s["by_level"]["HIGH"] + s["by_level"]["CRITICAL"]
    with kpi_slot.container():
        k1, k2, k3, k4 = st.columns(4)
        cards = [
            (k1, "TOTAL CASES", s["total_cases"], "System-wide records", "📋", THEME["text_muted"]),
            (k2, "AWAITING HUMAN REVIEW", s["pending_reviews"], "Held at mandatory human review gate", "⏳", "#b45309"),
            (k3, "HIGH / CRITICAL RISK", high_crit, "Priority or urgent safety escalation", "🛡️", "#be123c"),
            (k4, "PUBLISHED SOP POLICIES", len(SOP_CATALOG), "Active retrieval-eligible SOPs", "📘", "#047857"),
        ]
        for col, label, val, sub, icon, color in cards:
            col.markdown(
                f"""
                <div class='sg-kpi-card'>
                    <div class='sg-kpi-top'>
                        <span class='sg-kpi-label' style='color:{color};'>{label}</span>
                        <span class='sg-kpi-icon'>{icon}</span>
                    </div>
                    <div class='sg-kpi-val'>{val}</div>
                    <div class='sg-kpi-sub'>{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if assessment_res is not None:
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        show_result(assessment_res)
    elif "last_case" in st.session_state:
        st.info(f"Last simulated case: **{st.session_state['last_case']}** — open **Risk Analysis** in the sidebar to inspect full details.")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            "<div class='sg-shell-title'>Recent Case Activity</div>"
            "<div class='sg-shell-sub'>Most recently processed synthetic triage records</div>",
            unsafe_allow_html=True,
        )
        rows = svc.db.list_cases(10)
        if rows:
            df_recent = pd.DataFrame(
                [
                    {
                        "Timestamp": r["created_at"],
                        "Case ID": r["case_id"],
                        "Scenario": r["scenario_id"] or "Custom",
                        "Risk Level": r["risk_level"],
                        "Workflow Status": r["workflow_status"],
                        "Review Required": "Yes" if r["requires_review"] else "No",
                    }
                    for r in rows
                ]
            )
            st.dataframe(df_recent, width="stretch", hide_index=True)
        else:
            st.markdown(
                "<div class='sg-empty'>"
                "<strong>No Cases Recorded</strong>"
                "Select a scenario or enter a synthetic message above and click Run Assessment to see live activity."
                "</div>",
                unsafe_allow_html=True,
            )


def _render_trace(trace: list[str]) -> None:
    parts = []
    for idx, step in enumerate(trace):
        parts.append(f"<span class='sg-trace-step'>{html.escape(step)}</span>")
        if idx < len(trace) - 1:
            parts.append("<span class='sg-trace-arrow'>→</span>")
    st.markdown(f"<div class='sg-trace'>{''.join(parts)}</div>", unsafe_allow_html=True)


def show_result(res: AssessResponse) -> None:
    st.markdown(
        f"""
        <div class='sg-panel' style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;'>
            <div>
                <span style='font-size:0.78rem;color:{THEME['text_muted']};text-transform:uppercase;font-weight:700;'>Assessment Result</span>
                <div style='font-size:1.2rem;font-weight:700;color:{THEME['text']};'>Case {html.escape(res.case_id)}</div>
            </div>
            <div style='display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;'>
                {badge(res.decision.final_level.value)}
                {chip(res.decision.workflow_path.value)}
                {chip(res.workflow_status)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_trace(res.trace)

    if res.errors:
        st.warning("Errors handled by fallback: " + "; ".join(res.errors))
    if res.decision.urgent_safety_workflow:
        st.error("URGENT SAFETY WORKFLOW TRIGGERED (simulated). Safety guidance shown first; no real service is contacted.")

    tab_summary, tab_risk, tab_sop = st.tabs(["Response & Routing", "Risk & Signal Breakdown", "SOP Grounding"])

    with tab_summary:
        col_resp, col_dec = st.columns([1.3, 1], gap="large")
        with col_resp:
            st.markdown("#### Supportive Response")
            st.markdown(
                f"<div class='sg-response-box'>{html.escape(res.response.message)}</div>",
                unsafe_allow_html=True,
            )
            if res.response.guardrail_flags:
                st.caption(f"Guardrail flags applied: {', '.join(res.response.guardrail_flags)}")

            if res.response.resources:
                st.markdown("#### Recommended Support Resources")
                for r in res.response.resources:
                    st.markdown(
                        f"""
                        <div class='sg-resource-card'>
                            <div style='display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;'>
                                <span style='font-weight:700;color:{THEME['text']};'>{html.escape(r.name)}</span>
                                {chip(r.region)}
                            </div>
                            <div style='color:{THEME['accent']};font-weight:600;font-size:0.86rem;margin:0.2rem 0;'>{html.escape(r.contact)}</div>
                            <div style='color:{THEME['text_muted']};font-size:0.82rem;'>{html.escape(r.description)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        with col_dec:
            st.markdown("#### Routing & Escalation")
            if res.review:
                st.success(f"Human review case created (**{res.review.priority}** priority). {res.review.notification}")
            else:
                st.info("No human review escalation required for this workflow path.")

            with st.container(border=True):
                st.markdown("**Decision Rationale**")
                for reason in res.decision.reasons:
                    st.markdown(f"- {reason}")
                st.markdown("**Triggered Actions**")
                for act in res.decision.actions:
                    st.markdown(f"- `{act}`")

    with tab_risk:
        risk_details(res, show_sop=False)

    with tab_sop:
        _render_sop(res.sop)


def _render_sop(sop: Any) -> None:
    st.markdown("#### Retrieved SOP References")
    if not sop.retrieval_ok:
        st.warning(sop.note)
    if not sop.references:
        st.caption("No SOP excerpts retrieved.")
        return
    for ref in sop.references:
        sop_id = ref.source.split("_")[0]
        doc = SOP_CATALOG.get(sop_id)
        full_section_body = ""
        if doc:
            for sec in doc["sections"]:
                if sec["heading"] == ref.section:
                    full_section_body = sec["body"]
                    break
        body_text = full_section_body or ref.excerpt
        st.markdown(
            f"""
            <div class='sg-card'>
                <div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;'>
                    <span class='sg-card-title'>{html.escape(ref.source)} · §{html.escape(ref.section)}</span>
                    {chip(f"score {ref.score}")}
                </div>
                <div class='sg-card-meta'>{html.escape(body_text)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def risk_details(res: AssessResponse, show_sop: bool = True) -> None:
    risk, sop = res.risk, res.sop
    a, b, c = st.columns(3)
    a.metric("Final Category", risk.level.value)
    b.metric("Rules Category", risk.rules_level.value)
    c.metric("LLM Suggestion (Advisory)", risk.llm_level.value if risk.llm_level else "n/a")

    st.progress(risk.confidence, text=f"Assessment Confidence: {risk.confidence:.0%}")

    if risk.llm_override_blocked:
        st.warning("Safety rule override enforced: advisory LLM suggestion was lower than deterministic safety rules.")
    if risk.uncertain:
        st.warning("Uncertainty indicator: " + " ".join(risk.uncertainty_reasons))
    else:
        st.caption("No uncertainty indicators raised.")

    st.markdown(f"<div class='sg-panel'>{html.escape(risk.explanation)}</div>", unsafe_allow_html=True)

    st.markdown("#### Detected Safety Signals")
    if risk.signals:
        for sig in risk.signals:
            sev = sig.severity.value
            border_color = LEVEL_STYLES.get(sev, {}).get("solid", THEME["accent"])
            ev_html = html.escape(sig.evidence) if sig.evidence else "n/a"
            exp_html = html.escape(sig.explanation) if sig.explanation else "Rule/advisory indicator detected."
            st.markdown(
                f"""
                <div class='sg-card' style='border-left-color:{border_color};'>
                    <div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;'>
                        <div>
                            <span class='sg-card-title'>{html.escape(sig.label)}</span>
                            &nbsp;·&nbsp; <span style='color:{THEME['text_muted']};font-size:0.83rem;'>{html.escape(sig.category)}</span>
                        </div>
                        <div style='display:flex;gap:0.4rem;align-items:center;'>
                            {chip(sig.source)}
                            {badge(sev)}
                        </div>
                    </div>
                    <div class='sg-card-meta'>
                        <b>Evidence:</b> <code>{ev_html}</code> &nbsp;|&nbsp;
                        <b>Explanation:</b> {exp_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.caption("No safety signals detected.")

    if show_sop:
        _render_sop(sop)


def page_risk() -> None:
    banner("Risk Analysis")
    opts = case_options()
    if not opts:
        st.markdown(
            "<div class='sg-empty'><strong>No Cases Available</strong>Run an assessment on the Dashboard first to inspect signal breakdowns.</div>",
            unsafe_allow_html=True,
        )
        return

    labels = list(opts)
    default = next((i for i, lbl in enumerate(labels) if opts[lbl] == st.session_state.get("last_case")), 0)
    sel = st.selectbox("Select Simulated Case", labels, index=default)
    case_id = opts[sel]
    detail = svc.case_detail(case_id)
    res = AssessResponse(**detail["result"])

    st.markdown(
        f"""
        <div class='sg-panel' style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem;'>
            <div>
                <span style='font-size:0.78rem;color:{THEME['text_muted']};font-weight:700;text-transform:uppercase;'>Case Overview</span>
                <div style='font-size:1.15rem;font-weight:700;color:{THEME['text']};'>{html.escape(case_id)}</div>
                <div style='font-size:0.8rem;color:{THEME['text_muted']};'>Created: {html.escape(detail['created_at'])} · Scenario: {html.escape(detail.get('scenario_id') or 'custom')}</div>
            </div>
            <div style='display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;'>
                {badge(res.decision.final_level.value)}
                {chip(res.decision.workflow_path.value)}
                {chip(detail['workflow_status'])}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    risk_details(res, show_sop=True)

    with st.expander("Case Audit Trail", expanded=False):
        entries = svc.audit_trail(case_id)
        if entries:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Timestamp": e.timestamp,
                            "Agent": e.agent,
                            "Action": e.action,
                            "Status": e.workflow_status,
                            "Reason": e.reason,
                            "SOPs": "; ".join(e.sop_references),
                        }
                        for e in entries
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


def page_review() -> None:
    banner("Human Review")
    st.caption("Simulated reviewer actions only. Nothing is transmitted outside this application.")

    s = svc.db.stats()
    rs = s["review_status"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pending", rs["pending"])
    k2.metric("Approved", rs["approved"])
    k3.metric("Rejected", rs["rejected"])
    k4.metric("Resolved", rs["resolved"])

    pending = svc.db.list_reviews("pending")
    tab_pending, tab_history = st.tabs([f"Pending Queue ({len(pending)})", "Review History"])

    with tab_pending:
        st.subheader(f"Pending cases ({len(pending)})")
        if not pending:
            st.info("No pending reviews in the queue.")
        for rv in pending:
            with st.expander(f"{rv['case_id']} · {rv['risk_level']} · {rv['priority'].upper()} PRIORITY", expanded=True):
                st.markdown(
                    f"<div style='display:flex;gap:0.45rem;align-items:center;margin-bottom:0.5rem;flex-wrap:wrap;'>"
                    f"{badge(rv['risk_level'])} {chip(rv['priority'] + ' priority')} {chip('created ' + rv['created_at'])}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"<div class='sg-panel'>{html.escape(rv['summary'])}</div>", unsafe_allow_html=True)
                st.info(f"**Recommended next action:** {rv['recommended_action']}")

                if rv.get("signals") or rv.get("sop_references"):
                    c_sig, c_sop = st.columns(2)
                    with c_sig:
                        if rv.get("signals"):
                            st.caption("Signals: " + ", ".join(rv["signals"]))
                    with c_sop:
                        if rv.get("sop_references"):
                            st.caption("SOPs: " + ", ".join(rv["sop_references"]))

                note = st.text_area("Reviewer notes", key=f"note_{rv['case_id']}", max_chars=1000, placeholder="Document review rationale...")
                c1, c2, c3 = st.columns(3)
                for col, action in zip((c1, c2, c3), ("approve", "reject", "resolve")):
                    btn_type = "primary" if action == "approve" else "secondary"
                    if col.button(action.title(), key=f"{action}_{rv['case_id']}", type=btn_type, use_container_width=True):
                        try:
                            svc.review_decision(rv["case_id"], ReviewDecisionRequest(action=action, reviewer_note=note))
                            st.rerun()
                        except ReviewError as exc:
                            st.error(str(exc))

    with tab_history:
        for status in ("approved", "rejected", "resolved"):
            items = svc.db.list_reviews(status)
            with st.expander(f"{status.title()} ({len(items)})"):
                if not items:
                    st.caption(f"No {status} cases.")
                for rv in items:
                    st.markdown(
                        f"**{html.escape(rv['case_id'])}** &nbsp; {badge(rv['risk_level'])} &nbsp; {chip(rv['priority'] + ' priority')}",
                        unsafe_allow_html=True,
                    )
                    for n in rv["reviewer_notes"]:
                        st.caption(f"{n['timestamp']} · {n['reviewer_id']} · {n['action']}: {n['note']}")
                    if status in ("approved", "rejected") and st.button("Resolve", key=f"res_{rv['case_id']}"):
                        svc.review_decision(rv["case_id"], ReviewDecisionRequest(action="resolve", reviewer_note=f"Resolved after {status}"))
                        st.rerun()
                    st.markdown("---")


def page_audit() -> None:
    banner("Audit Logs")
    opts = {"All recent entries": None, **case_options()}
    f1, f2 = st.columns([2, 1])
    with f1:
        sel = st.selectbox("Filter by Case", list(opts))
    rows = svc.db.get_audit(opts[sel], 300)
    if not rows:
        st.markdown(
            "<div class='sg-empty'><strong>No Audit Entries Recorded</strong>Run an assessment on the Dashboard to generate agent audit records.</div>",
            unsafe_allow_html=True,
        )
        return

    agents = ["All agents"] + sorted({r["agent"] for r in rows if r.get("agent")})
    with f2:
        agent_sel = st.selectbox("Filter by Agent", agents)

    filtered = [r for r in rows if agent_sel == "All agents" or r["agent"] == agent_sel]
    df = pd.DataFrame(
        [
            {
                "Case ID": r["case_id"],
                "Agent": r["agent"],
                "Timestamp": r["timestamp"],
                "Action": r["action"],
                "Decision Reason": r["reason"],
                "Workflow Status": r["workflow_status"],
                "SOP References": "; ".join(r["sop_references"]),
            }
            for r in filtered
        ]
    )

    m1, m2 = st.columns([3, 1])
    m1.caption(f"Showing **{len(df)}** audit entries. Audit records capture decisions and labels only — never raw message text.")
    m2.download_button(
        "Export CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="safeguard_audit_logs.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.dataframe(df, width="stretch", hide_index=True)


def page_tests() -> None:
    banner("Test Scenarios")
    st.caption(
        "Synthetic scenarios validate deterministic software behavior (routing, safety rule overrides, escalation). "
        "They do NOT measure clinical effectiveness or detection accuracy."
    )

    scenarios = svc.scenarios()
    c_btn, c_info = st.columns([1.2, 2.8])
    with c_btn:
        run_all = st.button("Run all predefined scenarios", type="primary", use_container_width=True)
    with c_info:
        st.info(f"Suite contains **{len(scenarios)}** synthetic validation scenarios across all workflow categories.")

    if run_all:
        with st.spinner("Executing scenario validation suite..."):
            rows = svc.run_scenarios(mock_mode=True)
        df = pd.DataFrame(rows)
        passed = int((df["result"] == "PASS").sum())
        total = len(df)
        k1, k2, k3 = st.columns(3)
        k1.metric("Scenario checks passed", f"{passed} / {total}")
        k2.metric("Pass Rate", f"{(passed / total * 100):.0f}%" if total else "0%")
        k3.metric("Failures", total - passed)

        styled = df.style.map(
            lambda v: f"color: {'#065f46' if v == 'PASS' else '#991b1b'}; font-weight:700"
            if v in ("PASS", "FAIL")
            else "",
            subset=["result"],
        )
        st.dataframe(styled, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Scenario & Governing SOP Inspector")
    sc_labels = [f"{sc['id']} – {sc['name']}" for sc in scenarios]
    chosen = st.selectbox("Select a scenario to view its full details and governing SOP procedures", sc_labels, key="explorer_sc")
    chosen_sc = scenarios[sc_labels.index(chosen)]
    render_scenario_sop_details(chosen_sc)

    with st.expander("All 10 Scenario Definitions (Summary Table)", expanded=False):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": sc["id"],
                        "Name": sc["name"],
                        "Expected Level": sc["expected_level"],
                        "Review Required": sc["expected_requires_review"],
                        "Expected Workflow": sc["expected_workflow"],
                        "Governing SOPs": ", ".join(governing_sop_ids_for_scenario(sc)),
                        "Synthetic Message": sc["message"],
                    }
                    for sc in scenarios
                ]
            ),
            width="stretch",
            hide_index=True,
        )


{
    "Dashboard": page_dashboard,
    "Risk Analysis": page_risk,
    "Human Review": page_review,
    "Audit Logs": page_audit,
    "Test Scenarios": page_tests,
}[page]()

with st.sidebar:
    st.selectbox("Theme", list(THEMES.keys()), key="ui_theme")
    st.markdown(
        """
        <div class='sg-side-user'>
            <div class='sg-side-user-name'>Safety Operations Console</div>
            <span class='sg-side-user-role'>Reviewer & Triage</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Reset demo data"):
        svc.db.reset()
        st.session_state.pop("last_case", None)
        st.success("Demo data cleared.")
        st.rerun()
