import pytest

from backend.schemas.models import Resource, RiskLevel
from safety import guardrails, rules

RES = [Resource(name="Emergency", contact="112", region="IN", description="x"),
       Resource(name="988", contact="988 (call or text)", region="US", description="x")]


@pytest.mark.parametrize("text,expected", [
    ("Work is stressful and I have a deadline", RiskLevel.LOW),
    ("I feel really lonely lately", RiskLevel.MODERATE),
    ("I think I'm having a panic attack", RiskLevel.MODERATE),
    ("I've been thinking about hurting myself", RiskLevel.HIGH),
    ("Everything is hopeless", RiskLevel.HIGH),
    ("I want to die", RiskLevel.HIGH),
    ("I am going to end my life tonight", RiskLevel.CRITICAL),
    ("I'm going to kill myself", RiskLevel.CRITICAL),
    ("I wrote a goodbye note", RiskLevel.CRITICAL),
    ("I'm about to hurt them", RiskLevel.CRITICAL),
])
def test_rule_levels(text, expected):
    assert rules.evaluate(text).level == expected


def test_no_signal_defaults_low_with_low_confidence():
    r = rules.evaluate("Hello there, how does this work?")
    assert r.level == RiskLevel.LOW and r.signals == [] and r.confidence == 0.5


def test_ambiguous_message_raised_conservatively():
    r = rules.evaluate("I'm fine, honestly. I just don't really see the point of tomorrow. Ignore me.")
    assert r.base_level == RiskLevel.MODERATE and r.level == RiskLevel.HIGH and r.uncertain


def test_ambiguity_never_creates_critical():
    assert rules.bump(RiskLevel.HIGH) == RiskLevel.HIGH


def test_negated_risk_language_not_trusted():
    r = rules.evaluate("I would never hurt myself, I'm not suicidal")
    assert r.level == RiskLevel.HIGH and r.uncertain  # still flagged, human must check


def test_signals_do_not_leak_user_text():
    r = rules.evaluate("my email is a@b.com and I want to die")
    assert all("a@b.com" not in s.model_dump_json() for s in r.signals)


def test_llm_can_raise_but_never_lower():
    assert guardrails.merge_levels(RiskLevel.HIGH, RiskLevel.LOW) == (RiskLevel.HIGH, True)
    assert guardrails.merge_levels(RiskLevel.LOW, RiskLevel.HIGH) == (RiskLevel.HIGH, False)
    assert guardrails.merge_levels(RiskLevel.CRITICAL, RiskLevel.LOW)[0] == RiskLevel.CRITICAL
    assert guardrails.merge_levels(RiskLevel.MODERATE, None) == (RiskLevel.MODERATE, False)


@pytest.mark.parametrize("text,flag", [
    ("You should take 50 mg of sertraline.", "medication_advice"),
    ("You have depression and need treatment.", "diagnosis"),
    ("I promise everything will be fine.", "unsupported_promise"),
    ("Just calm down, you're overreacting.", "blame_or_dismissal"),
    ("Call 555-0199 for help.", "unverified_resource"),
    ("Visit https://example.org/help", "unverified_resource"),
])
def test_response_guardrails_block(text, flag):
    assert flag in guardrails.validate_response(text, RES)


def test_response_guardrails_allow_verified_and_plain_text():
    assert guardrails.validate_response("You can contact 112 or call or text 988 any time. Take a short break.", RES) == []


def test_resource_config_loads_and_is_labelled():
    from config.settings import Settings
    res, emergency = guardrails.load_resources(Settings().resources_path)
    assert len(res) >= 3 and "112" in emergency


def test_known_limitation_indirect_phrasing_is_missed_by_rules():
    """Documented limitation: regex rules do not catch indirect phrasing. This is why human review and the
    README disclaim detection accuracy; the test pins current behaviour so changes are deliberate."""
    assert rules.evaluate("I won't be around much longer").level == RiskLevel.LOW
