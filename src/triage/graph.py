"""The triage agent as a LangGraph state machine.

    redact -> screen -> classify -> retrieve -> decide --auto--> draft -> guard --ok--> [review] -> send
                                                   |                         |
                                                   +--escalate--> summarise <+ (guard failed)

Optional nodes use Claude through LangChain (``llm`` argument): a structured-output classifier that is
used when the local model is unsure, and a drafter whose reply is checked by the claims guard. With
``require_review`` the graph pauses before sending (LangGraph ``interrupt``) until a person approves.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .classify import IntentModel, Prediction
from .kb import BM25, Article
from .policy import PolicyConfig, claims_guard, decide, draft_reply, summary
from .safety import looks_like_injection, p1_signal, redact


class LLM(Protocol):
    def classify(self, text: str, intents: list[str]) -> tuple[str, float]: ...
    def draft(self, text: str, article: Article) -> str: ...


class TriageState(TypedDict, total=False):
    ticket: str
    require_review: bool
    clean: str
    pii: dict[str, int]
    injection: bool
    p1: bool
    prediction: dict[str, Any]
    retrieved: list[tuple[str, float]]
    decision: dict[str, Any]
    reply: str
    guard_problems: list[str]
    outcome: Literal["auto_replied", "escalated", "held_for_review_rejected"]
    note: str
    trace: Annotated[list[str], operator.add]


def build_graph(
    model: IntentModel,
    articles: dict[str, Article],
    cfg: PolicyConfig,
    *,
    llm: LLM | None = None,
    llm_below: float = 0.5,
    checkpointer: Any | None = None,
) -> Any:
    search = BM25(articles)

    def redact_node(s: TriageState) -> TriageState:
        clean, counts = redact(s["ticket"])
        # Overwrite the original so later state (and its checkpoints) holds only the redacted text.
        return {"ticket": clean, "clean": clean, "pii": counts, "trace": [f"redact: {sum(counts.values())} item(s)"]}

    def screen(s: TriageState) -> TriageState:
        inj, p1 = looks_like_injection(s["clean"]), p1_signal(s["clean"])
        return {"injection": inj, "p1": p1, "trace": [f"screen: injection={inj} p1={p1}"]}

    def classify(s: TriageState) -> TriageState:
        p = model.predict(s["clean"])
        source = "local"
        if llm is not None and p.confidence < llm_below and not s["injection"]:
            intent, conf = llm.classify(s["clean"], model.classes)  # only redacted text leaves the system
            if intent in model.classes:
                p = Prediction(intent, conf, [(intent, conf)])
                source = "claude"
        return {
            "prediction": {"intent": p.intent, "confidence": p.confidence, "top": p.top},
            "trace": [f"classify ({source}): {p.intent} {p.confidence:.2f}"],
        }

    def retrieve(s: TriageState) -> TriageState:
        hits = search.search(s["clean"], k=3)
        return {"retrieved": hits, "trace": [f"retrieve: {hits[0][0]} {hits[0][1]:.1f}"]}

    def decide_node(s: TriageState) -> TriageState:
        p = s["prediction"]
        d = decide(
            Prediction(p["intent"], p["confidence"], p["top"]), s["retrieved"], injection=s["injection"], p1=s["p1"], cfg=cfg
        )
        return {"decision": d.__dict__, "trace": [f"decide: {d.action}" + (f" ({'; '.join(d.reasons)})" if d.reasons else "")]}

    def route(s: TriageState) -> str:
        return "draft" if s["decision"]["action"] == "auto_reply" else "summarise"

    def draft(s: TriageState) -> TriageState:
        art = articles[s["decision"]["article"]]
        text = llm.draft(s["clean"], art) if llm is not None else draft_reply(art)
        return {"reply": text, "trace": ["draft: " + ("claude" if llm else "extractive")]}

    def guard(s: TriageState) -> TriageState:
        problems = claims_guard(s["reply"], articles[s["decision"]["article"]])
        return {"guard_problems": problems, "trace": [f"guard: {'ok' if not problems else '; '.join(problems)}"]}

    def after_guard(s: TriageState) -> str:
        if s["guard_problems"]:
            return "summarise"
        return "review" if s.get("require_review") else "send"

    def review(s: TriageState) -> TriageState:
        ok = interrupt({"reply": s["reply"], "decision": s["decision"]})
        if ok is True:
            return {"trace": ["review: approved"]}
        return {"outcome": "held_for_review_rejected", "trace": ["review: rejected"]}

    def after_review(s: TriageState) -> str:
        return "summarise" if s.get("outcome") == "held_for_review_rejected" else "send"

    def send(s: TriageState) -> TriageState:
        return {"outcome": "auto_replied", "trace": ["send"]}

    def summarise(s: TriageState) -> TriageState:
        from .policy import Decision

        d = Decision(**s["decision"])
        if s.get("guard_problems"):
            d.reasons.append("the drafted reply failed the claims check")
        return {"outcome": "escalated", "note": summary(s["clean"], d), "trace": ["escalate"]}

    g = StateGraph(TriageState)
    for name, fn in [
        ("redact", redact_node),
        ("screen", screen),
        ("classify", classify),
        ("retrieve", retrieve),
        ("decide", decide_node),
        ("draft", draft),
        ("guard", guard),
        ("review", review),
        ("send", send),
        ("summarise", summarise),
    ]:
        g.add_node(name, fn)  # type: ignore[call-overload]  # the stubs cannot match a list of node callables
    g.add_edge(START, "redact")
    g.add_edge("redact", "screen")
    g.add_edge("screen", "classify")
    g.add_edge("classify", "retrieve")
    g.add_edge("retrieve", "decide")
    g.add_conditional_edges("decide", route, ["draft", "summarise"])
    g.add_edge("draft", "guard")
    g.add_conditional_edges("guard", after_guard, ["review", "send", "summarise"])
    g.add_conditional_edges("review", after_review, ["send", "summarise"])
    g.add_edge("send", END)
    g.add_edge("summarise", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
