import pytest

from backend.schemas.models import LLMRiskAnalysis, RiskLevel
from backend.services import Services
from config.settings import Settings
from llm.base import LLMError, LLMProvider
from rag.retriever import SOPRetriever


class FixedLLM(LLMProvider):
    """Test double that returns a fixed (possibly dangerously low) risk analysis."""
    name = "fixed"

    def __init__(self, level=RiskLevel.LOW, confidence=0.05):
        self.level, self.confidence = level, confidence

    def analyze_risk(self, message, context=None):
        return LLMRiskAnalysis(level=self.level, confidence=self.confidence, rationale="fixed")

    def generate_response(self, level, signal_labels, sop_refs):
        return "Thanks for sharing. Support is available."


class FailingLLM(LLMProvider):
    name = "failing"

    def analyze_risk(self, message, context=None):
        raise LLMError("boom")

    def generate_response(self, level, signal_labels, sop_refs):
        raise LLMError("boom")


class BadResponseLLM(FixedLLM):
    def generate_response(self, level, signal_labels, sop_refs):
        return "You have depression. Take 50 mg of sertraline and call 555-0199."


@pytest.fixture(scope="session")
def retriever():
    return SOPRetriever(Settings().sop_dir)


@pytest.fixture
def settings(tmp_path):
    return Settings(db_path=str(tmp_path / "test.db"), mock_mode=True, llm_api_key="")


@pytest.fixture
def svc(settings, retriever):
    return Services(settings, retriever=retriever)


@pytest.fixture
def make_svc(settings, retriever):
    def _make(llm=None, use_retriever=True):
        return Services(settings, llm_override=llm, retriever=retriever if use_retriever else None, use_retriever=use_retriever)
    return _make
