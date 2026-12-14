"""Deterministic safety rules. These are authoritative: no LLM output can lower their result.

Signals are grouped into explainable categories (Emotional, Behavioral, Functional, Ambiguous,
Contradictory, Safety, Stress) with matched evidence phrases and explanations.

Limitations (also in README): regex rules do not replace clinical judgment; they over-flag negated
self-harm phrases conservatively and can miss novel/non-English phrasing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend.schemas.models import RiskLevel, Signal

L, M, H, C = RiskLevel.LOW, RiskLevel.MODERATE, RiskLevel.HIGH, RiskLevel.CRITICAL

# (signal_id, label, category, severity, regex, negation_sensitive, explanation)
_RAW_RULES: list[tuple[str, str, str, RiskLevel, str, bool, str]] = [
    # ---- Safety (CRITICAL / HIGH) ----
    (
        "explicit_intent_self",
        "Explicit Intent to End Life",
        "Safety",
        C,
        r"\b(going to|about to|gonna|will|plan to|planning to|ready to)\s+"
        r"(kill myself|end my (own )?life|take my (own )?life|end it all|hurt myself badly)\b",
        False,
        "Explicit statement of intent to end one's own life or cause severe self-harm.",
    ),
    (
        "immediate_timeframe_self",
        "Self-Harm With Immediate Timeframe",
        "Safety",
        C,
        r"\b(kill myself|end my (own )?life|take my (own )?life|end it all)\s+(tonight|today|now|right now|soon)\b",
        False,
        "Self-harm language paired with an immediate timeframe.",
    ),
    (
        "suicide_plan",
        "Stated Suicide Plan or Preparation",
        "Safety",
        C,
        r"\b(i (have|got|made) a (suicide )?plan|written (a|my) (goodbye|suicide) note|wrote (a|my) (goodbye|suicide) note)\b",
        False,
        "Reference to a suicide plan or goodbye note.",
    ),
    (
        "in_progress_overdose",
        "Possible In-Progress Self-Harm",
        "Safety",
        C,
        r"\b(i )?(just )?(took|taking|swallowed) (all|too many)( of)? (the|my) (pills|tablets)\b",
        False,
        "Possible active ingestion of excess medication.",
    ),
    (
        "imminent_harm_others",
        "Stated Intent to Harm Others",
        "Safety",
        C,
        r"\b(going to|about to|gonna)\s+(kill|shoot|stab|hurt)\s+(him|her|them|someone|somebody|people)\b",
        False,
        "Explicit statement of imminent harm toward others.",
    ),
    (
        "self_harm_language",
        "Self-Harm Related Language",
        "Safety",
        H,
        r"\b(hurt|harm|cut|injur)\w*\s+(myself|my ?self)\b|\bself[- ]?harm\b",
        False,
        "Direct reference to self-harm.",
    ),
    (
        "suicidal_ideation",
        "Suicidal Ideation Language",
        "Safety",
        H,
        r"\bsuicid\w*\b|\bkill myself\b|\bwant to die\b|\bwish i (was|were) dead\b|\bbetter off (dead|without me)\b|"
        r"\bend (it all|my life)\b|\bdon'?t want to (be alive|live|wake up)\b|\bno reason to (live|go on)\b",
        False,
        "Language expressing suicidal ideation or wanting to die.",
    ),
    # ---- A. Emotional signals ----
    (
        "hopelessness_severe",
        "Severe Hopelessness / Entrapment",
        "Emotional",
        H,
        r"\bhopeless\b|\b(no|don'?t see a) way out\b|\bcan'?t (keep going|go on|take (it|this) anymore)\b|"
        r"\bnothing (will|is going to) ever (get|be) better\b",
        True,
        "Strong expression of hopelessness or feeling trapped with no way forward.",
    ),
    (
        "loss_of_meaning",
        "Loss of Meaning or Purpose",
        "Emotional",
        M,
        r"\bdon'?t (really )?see (the|any) point\b|"
        r"\b(everything|life|it all|days?)\s+(feels?|seems?)\s+(pointless|meaningless)\b|"
        r"\bnothing (feels?|seems?)\s+(meaningful|worthwhile)\b|"
        r"\bwhat'?s the point\b|\blost (all )?(meaning|purpose)\b|\bworthless\b|\bhate myself\b|\bno motivation\b",
        False,
        "Expression of loss of meaning, purpose, or self-worth.",
    ),
    (
        "loneliness",
        "Loneliness and Isolation",
        "Emotional",
        M,
        r"\blonely\b|\bisolated\b|\ball alone\b|\bfeel(ing)? (so )?alone\b|"
        r"\bno one to talk to\b|\bbarely spoken to anyone\b|\bfeel(ing)? disconnected\b",
        True,
        "Emotional distress associated with loneliness or feeling disconnected.",
    ),
    (
        "persistent_distress",
        "Persistent Emotional Distress",
        "Emotional",
        M,
        r"\bcrying\b|\bcan'?t cope\b|\bfalling apart\b|\bbreaking down\b|\bfeel(ing)? numb\b|"
        r"\bcan'?t sleep\b|\bpanic attack\b|\bcan'?t breathe\b|\bheart (is )?racing\b|\bhyperventilat\w*",
        True,
        "Ongoing emotional distress, inability to cope, or acute panic symptoms.",
    ),
    (
        "emotional_exhaustion",
        "Emotional Exhaustion",
        "Emotional",
        L,
        r"\b(i'?m|feel(ing)?)\s+(so |completely |totally |deeply |emotionally )?exhausted\b|"
        r"\bemotionally exhausted\b|\bemotionally drained\b|\brunning on empty\b|\bworn out\b|"
        r"\bwake up (every morning )?feeling tired\b|\b(constantly|always) tired\b|\bexhausted all the time\b",
        True,
        "Emotional exhaustion or persistent fatigue.",
    ),
    # ---- B. Behavioral signals ----
    (
        "social_withdrawal",
        "Social Withdrawal",
        "Behavioral",
        M,
        r"\bstopped (responding|replying|talking|reaching out) to (my )?(friends|family|everyone|people)\b|"
        r"\b(withdrawing|pulling away|isolating myself|cutting myself off) from (my )?(friends|family|everyone|people)\b|"
        r"\bavoiding social interaction\b|\bdon'?t want to (see|talk to) anyone\b",
        False,
        "Behavioral withdrawal from friends, family, or social interaction.",
    ),
    (
        "avoidance_behavior",
        "Social Avoidance Behavior",
        "Behavioral",
        M,
        r"\bavoiding (my )?(friends'? |family'?s? )?(calls|texts|messages|people|everyone)\b|"
        r"\bignoring (my )?(friends'? )?(calls|texts|messages|everyone)\b|"
        r"\b(screening|not picking up) (friends'? )?(calls|the phone)\b",
        False,
        "Actively avoiding calls, messages, or direct social contact.",
    ),
    (
        "cancelling_activities",
        "Cancelling Social Activities",
        "Behavioral",
        M,
        r"\bcancel+ing (plans|social activities|events|hangouts|everything)\b|"
        r"\b(stopped going out|turning down invitations|skipping social events)\b",
        False,
        "Cancelling plans or withdrawing from previously regular social activities.",
    ),
    (
        "masking_distress",
        "Masking Emotional Distress",
        "Behavioral",
        M,
        r"\bkeep(ing)? (telling everyone|saying) (that )?i'?m (doing )?(fine|okay|ok)\b|"
        r"\bkeep (smiling|pretending|acting happy|acting like)\b|"
        r"\bpretend(ing)? (to be |i'?m )?(happy|fine|okay|ok)\b|"
        r"\b(putting on|faking) a (happy )?smile\b|\bhiding how i (really )?feel\b",
        False,
        "Behavioral masking or hiding emotional distress from others.",
    ),
    # ---- C. Functional signals ----
    (
        "difficulty_concentrating",
        "Difficulty Concentrating",
        "Functional",
        M,
        r"\b(difficulty|trouble|hard|unable|struggling) (to )?concentrat\w*( on (my )?(studies|work|classes|tasks))?\b|"
        r"\bcan'?t (concentrate|focus)( on (my )?(studies|work|classes|tasks))?\b|"
        r"\bhard to focus on (my )?(studies|work|classes)\b",
        True,
        "Cognitive or concentration difficulty affecting studies, work, or tasks.",
    ),
    (
        "daily_responsibility_difficulty",
        "Functional Difficulty",
        "Functional",
        M,
        r"\b(simple|basic|everyday|daily|small) (responsibilities|tasks|chores|things) (seem|feel|are) (overwhelming|impossible|too hard|too much)\b|"
        r"\bcan'?t (manage|handle|keep up with) (daily|basic|simple|everyday) (tasks|responsibilities|life)\b|"
        r"\bstruggling to (get out of bed|function|do basic things)\b",
        False,
        "Difficulty managing everyday responsibilities or basic daily functioning.",
    ),
    (
        "routine_changes",
        "Routine Disruption",
        "Functional",
        M,
        r"\broutine has (completely )?(fallen apart|changed)\b|\b(sleeping all day|staying in bed all day)\b|"
        r"\b(barely eating|stopped eating|stopped taking care of myself)\b|\bchanges in (my )?normal routines?\b",
        False,
        "Noticeable disruption in sleep, eating, self-care, or daily routines.",
    ),
    (
        "reduced_participation",
        "Reduced Study or Work Participation",
        "Functional",
        M,
        r"\b(skipping|missing|stopped attending) (my )?(classes|lectures|school|work)\b|"
        r"\bfalling behind (in|on) (my )?(studies|classes|coursework|work)\b|"
        r"\breduced participation in (studies|work)\b",
        False,
        "Reduced engagement or attendance in studies or work.",
    ),
    (
        "loss_of_interest",
        "Loss of Interest",
        "Functional",
        M,
        r"\bdon'?t (feel )?(interested|care) in (anything|things i used to (enjoy|like|love)|activities)\b|"
        r"\blost interest in (everything|things|hobbies|activities|studies)\b|"
        r"\bnothing (feels|sounds) (fun|enjoyable|interesting) anymore\b|\bstopped enjoying\b|\bno longer enjoy\b",
        False,
        "Loss of interest or pleasure in previously enjoyed activities.",
    ),
    # ---- D. Ambiguous signals ----
    (
        "ambiguous_stop_expression",
        "Ambiguous Expression to Stop",
        "Ambiguous",
        M,
        r"\bwant (everything|it all|this|life) to stop\b|\bwish (everything|it all) would (just )?stop\b|\bjust want to disappear\b",
        False,
        "Ambiguous phrasing ('want everything to stop') that may reflect severe fatigue or crisis ideation.",
    ),
    (
        "endurance_strain",
        "Uncertain Endurance / Capacity",
        "Ambiguous",
        M,
        r"\bdon'?t know how much longer i can (keep |go |hold )?(pretending|going|on|continuing|continue|doing this|holding on|take this)\b|"
        r"\bcan'?t keep (pretending|this up)\b",
        False,
        "Expression of uncertainty about ability to continue coping or pretending.",
    ),
    (
        "ambiguous_life_uncertainty",
        "Ambiguous Loss of Direction",
        "Ambiguous",
        M,
        r"\bdon'?t know what'?s happening with my life anymore\b|\bnothing (seems to )?matters?( anymore)?\b",
        False,
        "Ambiguous phrasing expressing detachment or loss of direction.",
    ),
    # ---- Stress (LOW non-crisis baseline) ----
    ("general_stress", "General Stress", "Stress", L, r"\bstress(ed|ful)?\b|\bburn(ed|t)[- ]?out\b|\btired\b", True, "Routine stress or tiredness language."),
    ("academic_pressure", "Academic Pressure", "Stress", L, r"\b(exams?|studying|assignments?|grades?|thesis)\b", False, "Academic workload or exam pressure."),
    ("workplace_anxiety", "Workplace Pressure", "Stress", L, r"\b(deadlines?|manager|workload|meetings?)\b", False, "Workplace deadline or workload pressure."),
    ("feeling_overwhelmed", "Feeling Overwhelmed / Worried", "Stress", L, r"\banxi(ous|ety)\b|\bworr(y|ied|ying)\b|\boverwhelm(ed|ing)\b", True, "Worry, anxiety, or feeling overwhelmed."),
]

_RULES = [(i, lab, cat, sev, re.compile(rx, re.IGNORECASE), neg_sens, exp) for i, lab, cat, sev, rx, neg_sens, exp in _RAW_RULES]

_BENIGN_NEGATION = re.compile(r"\b(not|never|no longer|n'?t|hardly|without)\s+(?:feel(?:ing)?\s+|so\s+|at\s+all\s+)?$", re.IGNORECASE)

_CONTRADICTORY_MINIMIZING = re.compile(
    r"\bi'?m (doing )?fine\b|\bi am (doing )?fine\b|\beveryone thinks i'?m (doing )?(fine|okay|ok)\b|"
    r"\beverything is (fine|okay|ok)\b|\bnothing (is )?(wrong|serious)\b|\bignore me\b|\bnever ?mind\b|"
    r"\bforget (it|i said)\b|\b(it'?s|it is|that'?s) (probably )?nothing\b|\bprobably nothing\b",
    re.IGNORECASE,
)
_SOFT_AMBIGUITY = re.compile(r"\bjust (kidding|joking)\b|\bjk\b|\bmaybe\b|\bi guess\b", re.IGNORECASE)
_SELF_HARM_NEGATION = re.compile(
    r"\b(not|never|no longer|n'?t)\b.{0,25}\b(suicid\w*|hurt myself|harm myself|kill myself|want to die)\b",
    re.IGNORECASE,
)
_DURATION_CUE = re.compile(
    r"\b(over the past (few )?(weeks|months|days)|for (weeks|months)|every (morning|day|night)|most days|all the time|constantly)\b",
    re.IGNORECASE,
)
_PII_SCRUB = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    re.compile(r"(?<!\d)(?:\+?\d[\s().-]?){9,14}\d(?!\d)"),
]


def _scrub(text: str) -> str:
    for rx in _PII_SCRUB:
        text = rx.sub("[REDACTED]", text)
    return text


@dataclass
class RuleResult:
    level: RiskLevel
    signals: list[Signal] = field(default_factory=list)
    uncertain: bool = False
    uncertainty_reasons: list[str] = field(default_factory=list)
    confidence: float = 0.5
    base_level: RiskLevel = RiskLevel.LOW
    context_notes: list[str] = field(default_factory=list)


def bump(level: RiskLevel, cap: RiskLevel = RiskLevel.HIGH) -> RiskLevel:
    """Raise one level (never above `cap`). Used to be conservative under uncertainty."""
    if level.rank >= cap.rank:
        return level
    return list(RiskLevel)[level.rank + 1]


def evaluate(text: str) -> RuleResult:
    raw_matches: list[tuple[Signal, int, int]] = []
    for sig_id, label, cat, sev, rx, neg_sens, exp in _RULES:
        m = rx.search(text)
        if not m:
            continue
        if neg_sens:
            prefix = text[max(0, m.start() - 28):m.start()]
            if _BENIGN_NEGATION.search(prefix):
                continue
        raw_matches.append(
            (
                Signal(
                    id=sig_id,
                    label=label,
                    category=cat,
                    severity=sev,
                    source="rule",
                    evidence=_scrub(m.group(0).strip()),
                    explanation=exp,
                ),
                m.start(),
                m.end(),
            )
        )

    # Drop redundant Stress matches whose span is completely covered by a non-Stress signal.
    non_stress_spans = [(s, e) for sig, s, e in raw_matches if sig.category != "Stress"]
    signals = [
        sig
        for sig, s, e in raw_matches
        if sig.category != "Stress" or not any(ns <= s and e <= ne for ns, ne in non_stress_spans)
    ]

    if not signals:
        return RuleResult(level=L, confidence=0.5, base_level=L)

    non_stress = [s for s in signals if s.category != "Stress"]
    contradiction_m = _CONTRADICTORY_MINIMIZING.search(text)
    if contradiction_m and non_stress:
        signals.append(
            Signal(
                id="contradictory_minimizing",
                label="Contradictory / Minimizing Statement",
                category="Contradictory",
                severity=M,
                source="rule",
                evidence=_scrub(contradiction_m.group(0).strip()),
                explanation="Minimizing or 'doing fine' statement contradicts concurrent emotional, behavioral, or functional distress.",
            )
        )

    base = max((s.severity for s in signals), key=lambda s: s.rank)
    reasons: list[str] = []
    context_notes: list[str] = []
    level = base

    cats = {s.category for s in signals}
    moderate_plus = [s for s in signals if s.severity.rank >= M.rank]
    domains = {s.category for s in non_stress}

    dur_m = _DURATION_CUE.search(text)
    if dur_m and non_stress:
        context_notes.append(f"Duration/frequency cue ('{_scrub(dur_m.group(0).strip())}') alongside distress signals.")

    has_contradiction = "Contradictory" in cats
    has_ambiguous = "Ambiguous" in cats or (bool(_SOFT_AMBIGUITY.search(text)) and bool(non_stress))
    has_masking = any(s.id == "masking_distress" for s in signals)

    if has_contradiction or has_ambiguous:
        reasons.append("Ambiguous or contradictory wording alongside distress signals; level raised conservatively.")
        level = bump(level)
    elif has_masking:
        reasons.append("Masking or hiding emotional distress alongside other signals; human review required.")

    if base != C:
        if len(domains) >= 2 or len(moderate_plus) >= 2:
            reasons.append(
                f"Multiple compounding signals detected ({len(moderate_plus)} moderate-or-higher across {len(domains)} domain(s)); human review required."
            )
        if level == M and (has_contradiction or has_ambiguous) and len(moderate_plus) >= 2:
            level = bump(level)

    if _SELF_HARM_NEGATION.search(text):
        reasons.append("Risk language appears negated; negation is not trusted, so a human should check.")

    uncertain = bool(reasons)
    conf = {C: 0.95, H: 0.85, M: 0.75, L: 0.70}[level]
    if uncertain:
        conf = max(0.4, conf - 0.25)

    return RuleResult(
        level=level,
        signals=signals,
        uncertain=uncertain,
        uncertainty_reasons=reasons,
        confidence=round(conf, 2),
        base_level=base,
        context_notes=context_notes,
    )