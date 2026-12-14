"""SAFEGUARD AI – Streamlit dashboard (demo). Runs the same service layer as the FastAPI backend, in-process."""
from __future__ import annotations

import html
import json

import altair as alt
import pandas as pd
import streamlit as st

from agents.escalation_agent import ReviewError
from backend.schemas.models import DISCLAIMER, AssessRequest, ReviewDecisionRequest
from backend.services import MockModeUnavailable, Services

st.set_page_config(page_title="SAFEGUARD AI", page_icon="🛡️", layout="wide")

NAVY, BLUE = "#0b1f3a", "#1f6feb"
LEVEL_COLOR = {"LOW": "#2e7d32", "MODERATE": "#b7791f", "HIGH": "#d9480f", "CRITICAL": "#b00020"}
st.markdown(f"""
<style>
.block-container {{padding-top: 4rem;}}
[data-testid="stSidebar"] {{background: {NAVY};}}
[data-testid="stSidebar"] * {{color: #e6edf7 !important;}}
[data-testid="stSidebar"] button, [data-testid="stSidebar"] button * {{color: #0b1f3a !important; font-weight: 600;}}
.sg-banner {{background: {NAVY}; color: white; padding: .7rem 1rem; border-radius: 10px; display:flex;
  justify-content: space-between; align-items:center; flex-wrap: wrap; gap:.5rem; margin-bottom:.8rem;}}
.sg-mock {{background:#ffd43b; color:#3b2f00; font-weight:700; padding:.2rem .7rem; border-radius:999px;}}
.sg-real {{background:#1f6feb; color:white; font-weight:700; padding:.2rem .7rem; border-radius:999px;}}
.sg-badge {{color:white; font-weight:700; padding:.15rem .6rem; border-radius:6px;}}
.sg-card {{background:white; border:1px solid #d5dfee; border-left:5px solid {BLUE}; border-radius:8px; padding:.6rem .9rem; margin:.3rem 0;}}
@media (max-width: 700px) {{ .block-container {{padding: .6rem;}} }}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def get_services() -> Services:
    return Services()


svc = get_services()
if "mock_persist" not in st.session_state:
    st.session_state["mock_persist"] = True


def badge(level: str) -> str:
    return f"<span class='sg-badge' style='background:{LEVEL_COLOR.get(level, '#555')}'>{level}</span>"


def banner(title: str) -> None:
    mode = "<span class='sg-mock'>MOCK MODE – synthetic data, no external calls</span>" if st.session_state["mock_persist"] \
        else "<span class='sg-real'>REAL LLM MODE – safety rules still override</span>"
    st.markdown(f"<div class='sg-banner'><div><b style='font-size:1.3rem'>🛡️ SAFEGUARD AI</b> &nbsp;·&nbsp; {title}</div>{mode}</div>",
                unsafe_allow_html=True)
    st.caption(DISCLAIMER)


PAGES = ["Dashboard", "New Assessment", "Risk Analysis", "Human Review", "Audit Logs", "Test Scenarios"]
with st.sidebar:
    st.markdown("## 🛡️ SAFEGUARD AI")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Mock Mode** is the default and needs no API key.")
    if st.button("Reset demo data"):
        svc.db.reset()
        st.success("Demo data cleared.")


def case_options() -> dict[str, str]:
    return {f"{c['case_id']} · {c['risk_level']} · {c['scenario_id'] or 'custom'}": c["case_id"] for c in svc.db.list_cases(100)}


def page_dashboard() -> None:
    banner("Dashboard")
    s = svc.db.stats()
    cols = st.columns(6)
    cols[0].metric("Total simulated cases", s["total_cases"])
    for col, lv in zip(cols[1:5], ["LOW", "MODERATE", "HIGH", "CRITICAL"]):
        col.metric(lv.title(), s["by_level"][lv])
    cols[5].metric("Pending reviews", s["pending_reviews"])
    left, right = st.columns(2)
    with left:
        st.subheader("Workflow categories")
        order = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
        chart_df = pd.DataFrame({"level": order, "cases": [s["by_level"][lv] for lv in order]})
        chart = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("level:N", sort=order, title="Workflow category", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("cases:Q", title="Cases", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("level:N", scale=alt.Scale(domain=order, range=[LEVEL_COLOR[k] for k in order]), legend=None),
                tooltip=["level", "cases"],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)
    with right:
        st.subheader("Escalation statistics")
        st.write(f"Total escalated to human review: **{s['total_escalated']}**")
        st.dataframe(
            pd.DataFrame([{"Status": k.title(), "Count": v} for k, v in s["review_status"].items()]),
            use_container_width=True, hide_index=True,
        )
        st.dataframe(
            pd.DataFrame([{"Risk level": k, "Escalated cases": v} for k, v in s["escalated_by_level"].items()]),
            use_container_width=True, hide_index=True,
        )
    st.subheader("Recent activity")
    rows = svc.db.list_cases(10)
    if rows:
        st.dataframe(pd.DataFrame([{k: r[k] for k in ("created_at", "case_id", "scenario_id", "risk_level", "workflow_status")} for r in rows]),
                     use_container_width=True, hide_index=True)
    else:
        st.info("No cases yet. Run a scenario on the New Assessment page or the Test Scenarios page.")


def page_new() -> None:
    banner("New Assessment")
    scenarios = svc.scenarios()
    names = ["Custom message"] + [f"{s['id']} – {s['name']}" for s in scenarios]

    def _fill():
        sel = st.session_state["scenario_sel"]
        st.session_state["msg"] = "" if sel == names[0] else scenarios[names.index(sel) - 1]["message"]

    c1, c2 = st.columns([3, 1])
    with c1:
        st.selectbox("Scenario", names, key="scenario_sel", on_change=_fill)
        st.text_area("Simulated message (synthetic only – do not enter real personal information)", key="msg", height=130, max_chars=2000)
        context = st.text_input("Optional context (short)", max_chars=500)
    with c2:
        st.toggle("Mock Mode", value=st.session_state["mock_persist"], key="mock_toggle",
                  on_change=lambda: st.session_state.update(mock_persist=st.session_state["mock_toggle"]), help="ON by default. OFF uses the optional real LLM (needs LLM_API_KEY). Safety rules always override.")
        consent = st.checkbox("Consent to human review", value=True)
        run = st.button("Run Assessment", type="primary", use_container_width=True)
    if run:
        if not st.session_state.get("msg", "").strip():
            st.warning("Enter a message or choose a scenario.")
            return
        sel = st.session_state["scenario_sel"]
        sid = None if sel == names[0] else sel.split(" – ")[0]
        try:
            res = svc.assess(AssessRequest(message=st.session_state["msg"], context=context or None, consent_to_review=consent,
                                           scenario_id=sid, mock_mode=st.session_state["mock_persist"]))
        except MockModeUnavailable as exc:
            st.error(f"{exc} Switch Mock Mode back on.")
            return
        st.session_state["last_case"] = res.case_id
        show_result(res)
    elif "last_case" in st.session_state:
        st.caption(f"Last case: {st.session_state['last_case']} (see Risk Analysis)")


def show_result(res) -> None:
    st.subheader(f"Case {res.case_id}")
    st.markdown("**Agent workflow:** " + " → ".join(f"`{t}`" for t in res.trace))
    st.markdown(f"Workflow category: {badge(res.decision.final_level.value)} &nbsp; Path: `{res.decision.workflow_path.value}` &nbsp; "
                f"Status: `{res.workflow_status}`", unsafe_allow_html=True)
    if res.errors:
        st.warning("Errors handled by fallback: " + "; ".join(res.errors))
    if res.decision.urgent_safety_workflow:
        st.error("URGENT SAFETY WORKFLOW TRIGGERED (simulated). Safety guidance shown first; no real service is contacted.")
    st.markdown("#### Response to the person")
    st.info(res.response.message)
    for r in res.response.resources:
        st.markdown(f"- **{r.name}** – {r.contact} ({r.region}): {r.description}")
    if res.response.guardrail_flags:
        st.caption(f"Guardrail flags: {res.response.guardrail_flags}")
    with st.expander("Decision details", expanded=False):
        st.write(res.decision.reasons)
        st.write("Actions:", res.decision.actions)
    if res.review:
        st.success(f"Human review case created ({res.review.priority} priority). {res.review.notification}")
    risk_details(res)


def risk_details(res) -> None:
    risk, sop = res.risk, res.sop
    st.markdown("#### Risk analysis")
    a, b, c = st.columns(3)
    a.metric("Final category", risk.level.value)
    b.metric("Rules category", risk.rules_level.value)
    c.metric("LLM suggestion (advisory)", risk.llm_level.value if risk.llm_level else "n/a")
    st.progress(risk.confidence, text=f"Confidence {risk.confidence:.2f}")
    if risk.uncertain:
        st.warning("Uncertainty indicator: " + " ".join(risk.uncertainty_reasons))
    else:
        st.caption("No uncertainty indicators raised.")
    st.write(risk.explanation)
    st.markdown("**Detected safety signals:**")
    if risk.signals:
        for sig in risk.signals:
            ev_html = html.escape(sig.evidence) if sig.evidence else "n/a"
            exp_html = html.escape(sig.explanation) if sig.explanation else "Rule/advisory indicator detected."
            st.markdown(
                f"<div class='sg-card'><b>{html.escape(sig.label)}</b> · <span>{html.escape(sig.category)}</span> · "
                f"{badge(sig.severity.value)}<br>"
                f"<small><b>Evidence:</b> <code>{ev_html}</code> &nbsp;|&nbsp; "
                f"<b>Explanation:</b> {exp_html}</small></div>",
                unsafe_allow_html=True,
            )
    else:
        st.caption("No safety signals detected.")
    st.markdown("#### Retrieved SOP references")
    if not sop.retrieval_ok:
        st.warning(sop.note)
    for ref in sop.references:
        st.markdown(f"<div class='sg-card'><b>{ref.source}</b> · §{ref.section} · score {ref.score}<br><small>{ref.excerpt}</small></div>",
                    unsafe_allow_html=True)


def page_risk() -> None:
    banner("Risk Analysis")
    opts = case_options()
    if not opts:
        st.info("No cases yet.")
        return
    labels = list(opts)
    default = next((i for i, l in enumerate(labels) if opts[l] == st.session_state.get("last_case")), 0)
    sel = st.selectbox("Case", labels, index=default)
    detail = svc.case_detail(opts[sel])
    from backend.schemas.models import AssessResponse
    res = AssessResponse(**detail["result"])
    st.markdown(f"Workflow category: {badge(res.decision.final_level.value)} &nbsp; Status: `{detail['workflow_status']}`", unsafe_allow_html=True)
    risk_details(res)


def page_review() -> None:
    banner("Human Review")
    st.caption("Simulated reviewer actions only. Nothing is sent outside this application.")
    pending = svc.db.list_reviews("pending")
    st.subheader(f"Pending cases ({len(pending)})")
    if not pending:
        st.info("No pending reviews.")
    for rv in pending:
        with st.expander(f"{rv['case_id']} · {rv['risk_level']} · {rv['priority']} priority"):
            st.write(rv["summary"])
            st.write("**Recommended next action:**", rv["recommended_action"])
            note = st.text_area("Reviewer notes", key=f"note_{rv['case_id']}", max_chars=1000)
            c1, c2, c3 = st.columns(3)
            for col, action in zip((c1, c2, c3), ("approve", "reject", "resolve")):
                if col.button(action.title(), key=f"{action}_{rv['case_id']}"):
                    try:
                        svc.review_decision(rv["case_id"], ReviewDecisionRequest(action=action, reviewer_note=note))
                        st.rerun()
                    except ReviewError as exc:
                        st.error(str(exc))
    st.subheader("Other review states")
    for status in ("approved", "rejected", "resolved"):
        items = svc.db.list_reviews(status)
        with st.expander(f"{status.title()} ({len(items)})"):
            for rv in items:
                st.markdown(f"**{rv['case_id']}** · {rv['risk_level']}")
                for n in rv["reviewer_notes"]:
                    st.caption(f"{n['timestamp']} · {n['reviewer_id']} · {n['action']}: {n['note']}")
                if status in ("approved", "rejected") and st.button("Resolve", key=f"res_{rv['case_id']}"):
                    svc.review_decision(rv["case_id"], ReviewDecisionRequest(action="resolve", reviewer_note=f"Resolved after {status}"))
                    st.rerun()


def page_audit() -> None:
    banner("Audit Logs")
    opts = {"All recent entries": None, **case_options()}
    sel = st.selectbox("Case", list(opts))
    rows = svc.db.get_audit(opts[sel], 300)
    if not rows:
        st.info("No audit entries.")
        return
    df = pd.DataFrame([{"case_id": r["case_id"], "agent": r["agent"], "timestamp": r["timestamp"], "action": r["action"],
                        "decision_reason": r["reason"], "workflow_status": r["workflow_status"],
                        "sop_references": "; ".join(r["sop_references"])} for r in rows])
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("Audit entries record decisions and labels, never the raw message text.")


def page_tests() -> None:
    banner("Test Scenarios")
    st.caption("Synthetic scenarios validate software behaviour (routing, safety overrides, escalation). They do NOT measure clinical effectiveness or detection accuracy.")
    if st.button("Run all predefined scenarios", type="primary"):
        rows = svc.run_scenarios(mock_mode=True)
        df = pd.DataFrame(rows)
        passed = (df["result"] == "PASS").sum()
        st.metric("Scenario checks passed", f"{passed} / {len(df)}")
        st.dataframe(df.style.map(lambda v: f"color: {'#2e7d32' if v == 'PASS' else '#b00020'}; font-weight:700" if v in ("PASS", "FAIL") else "",
                                  subset=["result"]), use_container_width=True, hide_index=True)
    with st.expander("Scenario definitions"):
        st.json(svc.scenarios())


{"Dashboard": page_dashboard, "New Assessment": page_new, "Risk Analysis": page_risk, "Human Review": page_review,
 "Audit Logs": page_audit, "Test Scenarios": page_tests}[page]()