from triage.classify import Prediction
from triage.kb import BM25, load
from triage.policy import PolicyConfig, claims_guard, decide, draft_reply

KB = load()
CFG = PolicyConfig(tau=0.6, sigma=1.0)


def test_search_finds_the_right_article() -> None:
    s = BM25(KB)
    assert s.search("I forgot my password and the reset link expired")[0][0] == "reset-password"
    assert s.search("export all clients to a CSV spreadsheet")[0][0] == "export-data"


def pred(intent: str, conf: float, others: list[tuple[str, float]] | None = None) -> Prediction:
    return Prediction(intent, conf, [(intent, conf), *(others or [])])


def test_confident_answerable_ticket_is_answered() -> None:
    d = decide(pred("password_reset", 0.9), [("reset-password", 6.0)], injection=False, p1=False, cfg=CFG)
    assert d.action == "auto_reply" and d.article == "reset-password"


def test_every_safeguard_escalates() -> None:
    hit = [("reset-password", 6.0)]
    assert decide(pred("password_reset", 0.4), hit, injection=False, p1=False, cfg=CFG).action == "escalate"
    assert decide(pred("password_reset", 0.9), hit, injection=True, p1=False, cfg=CFG).action == "escalate"
    assert decide(pred("password_reset", 0.9), hit, injection=False, p1=True, cfg=CFG).urgency == "P1"
    assert decide(pred("password_reset", 0.9), [("export-data", 6.0)], injection=False, p1=False, cfg=CFG).action == "escalate"
    assert decide(pred("double_charge", 0.99), hit, injection=False, p1=False, cfg=CFG).action == "escalate"
    risky = pred("password_reset", 0.8, [("security_incident", 0.2)])
    assert decide(risky, hit, injection=False, p1=False, cfg=CFG).urgency == "P1"


def test_claims_guard_catches_invented_promises() -> None:
    art = KB["reset-password"]
    assert claims_guard(draft_reply(art), art) == []
    bad = "Hi, we have refunded you $50 and the link works for 24 hours."
    problems = claims_guard(bad, art)
    assert any("50" in p for p in problems) and any("refund" in p for p in problems)
