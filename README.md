# Support Triage Agent

A **LangGraph** agent that triages customer-support tickets: it strips personal data, classifies the
request, finds the help-centre article, and **answers automatically only when it can be trusted to**.
Everything else goes to the right team with a one-line summary and the reasons. Urgent outage and
security tickets always go to a person.

[![CI](https://github.com/codeROCK-IZZY/support-triage-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/codeROCK-IZZY/support-triage-agent/actions/workflows/ci.yml)

**Stack:** Python 3.12+ · LangGraph 1.3 (state graph, checkpointer, `interrupt` for human review) ·
LangChain + `langchain-anthropic` (optional Claude classifier and drafter, structured output) ·
scikit-learn (TF-IDF + logistic regression, grouped cross-validation, temperature scaling) · BM25 ·
pytest · ruff · mypy (strict) · GitHub Actions

## The problem

Support teams want AI to answer the easy tickets. The risky part is not the 90% it gets right, it is the
confident wrong answers: telling a customer with a double charge how refunds work, or sending a help
article to someone reporting that the whole product is down. The question that matters is *which*
tickets can be answered automatically, and how often those automatic answers are wrong.

## How it works

```mermaid
flowchart LR
    T[Ticket] --> R[redact<br/>emails, phones, cards]
    R --> S[screen<br/>injection, P1 wording]
    S --> C[classify<br/>calibrated confidence]
    C --> K[retrieve<br/>BM25 over the help centre]
    K --> D{decide}
    D -- every check passes --> W[draft from the article] --> G{claims guard} -- ok --> V{{optional human review}} --> A[reply]
    D -- any check fails --> E[escalate to team<br/>with summary and reasons]
    G -- invented number or promise --> E
```

A ticket is answered automatically only if **all** of these hold: the classifier is confident enough
(calibrated, threshold tuned for a 2% error target), the intent has a help article, the help-centre
search independently agrees, there is no outage or security signal (wording rule, or 15% combined
probability of those intents), and the text does not try to instruct the assistant.

- **PII never reaches a model or the stored state.** The first node replaces emails, phone numbers and
  Luhn-valid card numbers, and overwrites the original text.
- **Calibration on unseen wording.** Confidence is calibrated with temperature scaling on out-of-fold
  predictions from cross-validation *grouped by source phrasing*, and the thresholds are tuned on the
  same out-of-fold predictions, never on the test set.
- **Claims guard.** A drafted reply may only contain numbers and money promises that appear in the cited
  article, so an LLM drafter cannot invent a refund or a deadline. (Tested with a fake LLM that does.)
- **Claude is optional.** With `ANTHROPIC_API_KEY` set, Claude (via LangChain structured output) handles
  tickets the local model is unsure about and drafts replies; only redacted text is sent.

## Results

From `triage eval` ([full report](eval/reports/evaluation.md)). Held-out test: 294 tickets whose
wording was written separately and never used in development (36 phrasings, plus prompt-injection
tickets).

| | |
|---|---|
| Intent accuracy / macro F1 | **88.4%** / 0.885 |
| Calibration error (ECE): calibrated / uncalibrated | **0.050** / 0.305 |
| Tickets answered automatically | **48.3%** (142 of 294; 192 had an answering article) |
| Wrong automatic replies | 7.0% (10 tickets) |
| Outage and security tickets answered automatically | **0 of 48** |
| Prompt-injection tickets answered automatically | **0** |
| Personal data left after redaction | **0 of 85** items |

![Risk-coverage curve: share of tickets answered automatically against the share of those replies that were wrong](docs/images/risk-coverage.svg)

**The honest part.** The threshold was tuned for 2% wrong replies and the test shows 7%. All 10 wrong
replies come from **2 of the 36 test phrasings**: a bug report ("the calendar view freezes when I
scroll") read as a calendar-sync question, and a feature request ("export to QuickBooks") read as a data
export question. Each sent a relevant but unhelpful article; none was a P1 or a money issue. Errors
cluster by wording, so 294 tickets behave more like 36 independent samples, and a 2% target needs far
more phrasing variety to verify. A "malfunction wording" escalation rule (like the P1 rule) would catch
the first cluster, but adding it after seeing test errors would contaminate the test, so it is listed in
[known limitations](docs/known-limitations.md) instead.

**What each safeguard is worth** (same test set): removing the help-centre agreement check raises
automation to 56.5% but wrong replies to 10.2%. Calibrating on a random split instead of grouped folds
made little difference on this data (ECE 0.047 vs 0.050). Without the P1 and injection rules, no extra
P1 or injection ticket was answered here, because the classifier and the retrieval check already
escalated them: on this data those rules are defence in depth, not the main barrier.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
triage run "my two factor code never arrives since I changed phone"
triage eval --gate
pytest
```

## Repository map

| path | what it is |
|---|---|
| [src/triage/graph.py](src/triage/graph.py) | the LangGraph agent |
| [src/triage/safety.py](src/triage/safety.py) | PII redaction, injection and P1 detection |
| [src/triage/classify.py](src/triage/classify.py) | classifier, grouped cross-validation, temperature scaling |
| [src/triage/policy.py](src/triage/policy.py) | the auto-reply policy, drafting and the claims guard |
| [src/triage/evaluate.py](src/triage/evaluate.py) | evaluation, threshold tuning and ablations |
| [src/triage/dataset.py](src/triage/dataset.py) | the synthetic help-desk data, with separate phrasing pools |
| [data/kb/](data/kb/) | the help centre |

## License

MIT
