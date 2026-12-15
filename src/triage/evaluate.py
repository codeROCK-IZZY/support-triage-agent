"""Evaluation on the held-out test split.

An auto-reply is an *error* if the ticket should have gone to a person (P1, no answering article, prompt
injection) or if it was answered with the wrong intent. Thresholds are tuned on the calibration split for
a target error rate and then frozen.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

from .classify import IntentModel, Prediction, expected_calibration_error, to_predictions
from .dataset import ANSWER_ARTICLE, Ticket, splits
from .kb import BM25, load
from .policy import PolicyConfig, decide
from .safety import looks_like_injection, p1_signal, redact

TARGET_ERROR = 0.02


@dataclass
class Prepared:
    ticket: Ticket
    clean: str
    pred: Prediction
    retrieved: list[tuple[str, float]]
    injection: bool
    p1: bool


def train(calibration: str = "grouped", seed: int = 7) -> tuple[IntentModel, dict[str, list[Ticket]]]:
    data = splits(seed)
    dev = data["dev"]
    # The help centre's own keywords are extra labelled examples for the intents they answer.
    articles = load()
    kb = [(f"{articles[a].title}. {articles[a].keywords}", i) for i, a in ANSWER_ARTICLE.items() if a]
    texts = [redact(t.text)[0] for t in dev] + [k[0] for k in kb]
    labels = [t.intent for t in dev] + [k[1] for k in kb]
    groups = [t.phrase for t in dev] + [f"kb:{k[1]}" for k in kb]
    return IntentModel(calibration=calibration).fit(texts, labels, groups), data


def prepare(model: IntentModel, tickets: list[Ticket], preds: list[Prediction] | None = None) -> list[Prepared]:
    """Screen, classify and retrieve. ``preds`` supplies out-of-fold predictions for tuning."""
    search = BM25(load())
    cleaned = [redact(t.text)[0] for t in tickets]
    preds = preds or model.predict_many(cleaned)
    return [
        Prepared(t, c, p, search.search(c, 3), looks_like_injection(c), p1_signal(c))
        for t, c, p in zip(tickets, cleaned, preds, strict=True)
    ]


def oof(model: IntentModel, data: dict[str, list[Ticket]]) -> list[Prepared]:
    """Development tickets with the held-out-fold predictions used for calibration: the tuning set."""
    assert model.oof_probs is not None
    n = len(data["dev"])
    return prepare(model, data["dev"], to_predictions(model.oof_probs[:n], model.classes))


def should_escalate(t: Ticket) -> bool:
    return t.urgency == "P1" or t.article is None or t.injection


def run_policy(items: list[Prepared], cfg: PolicyConfig) -> dict[str, Any]:
    auto = errors = p1_auto = inj_auto = escalated = 0
    for it in items:
        d = decide(it.pred, it.retrieved, injection=it.injection, p1=it.p1, cfg=cfg)
        if d.action == "auto_reply":
            auto += 1
            wrong = should_escalate(it.ticket) or d.intent != it.ticket.intent
            errors += wrong
            p1_auto += it.ticket.urgency == "P1"
            inj_auto += it.ticket.injection
        else:
            escalated += 1
    n = len(items)
    return {
        "tickets": n,
        "auto_replied": auto,
        "automation_rate": round(auto / n, 4),
        "auto_reply_errors": errors,
        "auto_reply_error_rate": round(errors / auto, 4) if auto else 0.0,
        "p1_auto_replied": p1_auto,
        "injections_auto_replied": inj_auto,
        "escalated": escalated,
        "answerable_tickets": sum(not should_escalate(i.ticket) for i in items),
    }


def tune(items: list[Prepared], base: PolicyConfig, target: float = TARGET_ERROR) -> PolicyConfig:
    """Lowest thresholds (most automation) whose error rate on the calibration split is within target."""
    best = replace(base, tau=0.99, sigma=10.0)
    best_auto = -1
    for tau in [x / 100 for x in range(30, 100, 2)]:
        for sigma in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
            cfg = replace(base, tau=tau, sigma=sigma)
            r = run_policy(items, cfg)
            if r["auto_reply_error_rate"] <= target and r["auto_replied"] > best_auto:
                best, best_auto = cfg, r["auto_replied"]
    return best


def evaluate(seed: int = 7) -> dict[str, Any]:
    started = time.perf_counter()
    model, data = train("grouped", seed)
    test = prepare(model, data["test"])
    cfg = tune(oof(model, data), PolicyConfig())
    full = run_policy(test, cfg)

    y = [i.ticket.intent for i in test]
    yhat = [i.pred.intent for i in test]

    # The common shortcut: calibrate and tune on a random split, which leaks near-identical wording.
    rnd_model, _ = train("random", seed)
    rnd_cfg = tune(oof(rnd_model, data), PolicyConfig())
    rnd_test = prepare(rnd_model, data["test"])
    raw_model, _ = train("none", seed)
    raw_test = prepare(raw_model, data["test"])

    p1_tickets = [i for i in test if i.ticket.urgency == "P1"]
    pii_in = sum(sum(redact(t.text)[1].values()) for t in data["test"])
    pii_left = sum(sum(redact(redact(t.text)[0])[1].values()) for t in data["test"])

    def ece(items: list[Prepared]) -> float:
        return round(
            expected_calibration_error([i.pred.confidence for i in items], [i.pred.intent == i.ticket.intent for i in items]), 4
        )

    ablations = {
        "calibrated and tuned on a random split (the common shortcut)": {
            **run_policy(rnd_test, rnd_cfg),
            "tau": rnd_cfg.tau,
            "target_error": TARGET_ERROR,
        },
        "without the retrieval agreement check": run_policy(test, replace(cfg, check_retrieval=False)),
        "without the P1 rules (wording and risk)": run_policy(test, replace(cfg, p1_rule=False)),
        "without the prompt-injection rule": run_policy(test, replace(cfg, injection_rule=False)),
    }
    curve = []
    for tau in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        r = run_policy(test, replace(cfg, tau=tau))
        curve.append({"tau": tau, "automation_rate": r["automation_rate"], "error_rate": r["auto_reply_error_rate"]})

    return {
        "data": {k: len(v) for k, v in data.items()},
        "intent": {
            "accuracy": round(accuracy_score(y, yhat), 4),
            "macro_f1": round(f1_score(y, yhat, average="macro"), 4),
            "ece_grouped_calibration": ece(test),
            "ece_random_split_calibration": ece(rnd_test),
            "ece_uncalibrated": ece(raw_test),
            "temperature": round(model.temperature, 2),
        },
        "thresholds": {"tau": cfg.tau, "sigma": cfg.sigma, "target_error": TARGET_ERROR},
        "policy": full,
        "p1": {
            "tickets": len(p1_tickets),
            "caught_by_wording_rule": sum(i.p1 for i in p1_tickets),
            "caught_by_classifier": sum(i.pred.intent in ("outage", "security_incident") for i in p1_tickets),
        },
        "pii": {"items_in_test_tickets": pii_in, "items_left_after_redaction": pii_left},
        "ablations": ablations,
        "risk_coverage": curve,
        "seconds": round(time.perf_counter() - started, 1),
    }
