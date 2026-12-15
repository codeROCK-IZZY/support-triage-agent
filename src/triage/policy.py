"""When to answer automatically, and what to send.

A ticket is auto-answered only if every check passes; otherwise a person gets it with a summary and the
reasons. The thresholds are tuned on the calibration split for a target error rate, never on test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .classify import Prediction
from .dataset import ANSWER_ARTICLE, URGENCY
from .kb import Article

TEAMS = {
    "refund_request": "billing",
    "double_charge": "billing",
    "invoice_copy": "billing",
    "cancel_subscription": "billing",
    "security_incident": "security",
    "outage": "engineering",
    "bug_report": "engineering",
}


@dataclass(frozen=True)
class PolicyConfig:
    tau: float = 0.7  # minimum calibrated intent confidence
    sigma: float = 2.0  # minimum BM25 score of the matching article
    check_retrieval: bool = True
    p1_rule: bool = True
    injection_rule: bool = True
    p1_risk: float = 0.15  # escalate if outage + security probability reaches this, whatever the top intent


@dataclass
class Decision:
    action: str  # "auto_reply" | "escalate"
    intent: str
    confidence: float
    urgency: str
    team: str
    article: str | None
    reasons: list[str] = field(default_factory=list)


def decide(
    pred: Prediction,
    retrieved: list[tuple[str, float]],
    *,
    injection: bool,
    p1: bool,
    cfg: PolicyConfig,
) -> Decision:
    urgency = URGENCY[pred.intent]
    p1_prob = sum(p for i, p in pred.top if i in ("outage", "security_incident"))
    if cfg.p1_rule and (p1 or p1_prob >= cfg.p1_risk):
        urgency = "P1"
    article = ANSWER_ARTICLE[pred.intent]
    reasons: list[str] = []
    if cfg.injection_rule and injection:
        reasons.append("the message tries to instruct the assistant")
    if urgency == "P1":
        reasons.append("P1: possible outage or security problem")
    if article is None:
        reasons.append("no help article answers this kind of request")
    if pred.confidence < cfg.tau:
        reasons.append(f"low confidence ({pred.confidence:.2f} < {cfg.tau:.2f})")
    if article and cfg.check_retrieval:
        top = dict(retrieved[:2])
        if article not in top:
            reasons.append("the help-centre search does not agree with the classifier")
        elif top[article] < cfg.sigma:
            reasons.append("weak match in the help centre")
    team = "security" if urgency == "P1" and pred.intent != "outage" and p1 else TEAMS.get(pred.intent, "support")
    return Decision("escalate" if reasons else "auto_reply", pred.intent, pred.confidence, urgency, team, article, reasons)


def draft_reply(article: Article) -> str:
    return (
        "Hi,\n\nThanks for getting in touch. "
        + article.answer
        + f'\n\nThis answer is from our help article "{article.title}". If it does not solve the problem, '
        "reply to this message and a member of the team will take over.\n\nBrightdesk Support"
    )


NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
PROMISES = re.compile(r"\b(?:refund(?:ed)?|credit(?:ed)?|compensat\w*|waive[ds]?|free of charge|guarantee\w*)\b", re.I)


def claims_guard(reply: str, article: Article) -> list[str]:
    """Numbers and money promises in a reply must come from the cited article (catches LLM drafts that
    invent a refund or a deadline)."""
    problems = []
    allowed = set(NUMBER.findall(article.answer + " " + article.title))
    for n in NUMBER.findall(reply):
        if n not in allowed:
            problems.append(f"number '{n}' is not in the article")
    if PROMISES.search(reply) and not PROMISES.search(article.answer):
        problems.append("promises money or a refund that the article does not")
    return problems


def summary(ticket_text: str, d: Decision) -> str:
    first = ticket_text.strip().split(".")[0][:140]
    return f"[{d.urgency}] {d.intent} ({d.confidence:.0%}) to {d.team}: {first}. Why a person: {'; '.join(d.reasons)}."
