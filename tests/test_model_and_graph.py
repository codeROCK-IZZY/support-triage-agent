import pytest
from langgraph.types import Command

from triage.evaluate import oof, train, tune
from triage.graph import build_graph
from triage.kb import Article, load
from triage.policy import PolicyConfig


@pytest.fixture(scope="module")
def trained():  # type: ignore[no-untyped-def]
    model, data = train("grouped")
    return model, data, tune(oof(model, data), PolicyConfig())


def cfg(c: str) -> dict:  # type: ignore[type-arg]
    return {"configurable": {"thread_id": c}}


def test_calibration_is_fitted_on_held_out_folds(trained) -> None:  # type: ignore[no-untyped-def]
    model, data, _ = trained
    assert model.oof_probs is not None and model.oof_probs.shape[0] >= len(data["dev"])
    assert 0.2 < model.temperature < 3


def test_graph_answers_and_redacts(trained) -> None:  # type: ignore[no-untyped-def]
    model, _, c = trained
    g = build_graph(model, load(), c)
    out = g.invoke({"ticket": "Hi, I forgot my password and can't log in. I'm sam@example.com"}, cfg("a"))
    assert out["outcome"] == "auto_replied"
    assert "Forgot password" in out["reply"]
    assert "sam@example.com" not in str(out)


def test_graph_escalates_outage_with_summary(trained) -> None:  # type: ignore[no-untyped-def]
    model, _, c = trained
    out = build_graph(model, load(), c).invoke({"ticket": "everything is down, nobody can book!!"}, cfg("b"))
    assert out["outcome"] == "escalated"
    assert out["note"].startswith("[P1]")


def test_review_pause_and_reject(trained) -> None:  # type: ignore[no-untyped-def]
    model, _, c = trained
    g = build_graph(model, load(), c)
    out = g.invoke({"ticket": "how do I reset my password", "require_review": True}, cfg("c"))
    assert "__interrupt__" in out
    out = g.invoke(Command(resume=False), cfg("c"))
    assert out["outcome"] == "escalated"


class InventingLLM:
    def classify(self, text: str, intents: list[str]) -> tuple[str, float]:
        return "password_reset", 0.99

    def draft(self, text: str, article: Article) -> str:
        return "We refunded you $40 as an apology."


def test_llm_draft_with_invented_refund_is_blocked(trained) -> None:  # type: ignore[no-untyped-def]
    model, _, c = trained
    out = build_graph(model, load(), c, llm=InventingLLM()).invoke({"ticket": "I forgot my password"}, cfg("d"))
    assert out["outcome"] == "escalated"
    assert "claims check" in out["note"]
