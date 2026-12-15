# Known limitations

- **Synthetic tickets.** Tickets are generated from hand-written phrasings with random openers, context,
  PII, typos and casing. Real tickets are longer, mix several requests and use product slang. The test
  set has only 36 distinct phrasings, so its error rate is uncertain: errors are clustered by phrasing.
- **Training wording was expanded after the first evaluation run.** The first run trained on 5-6
  phrasings per intent and reached 60% accuracy on the test wording. More training phrasings and a
  separate calibration pool were added; the test phrasings were not changed. This is recorded here so
  the numbers can be judged with that in mind.
- **The 2% error target is not met on test (7%).** The cause is two phrasings that overlap lexically with
  other intents (see the README). A malfunction-wording escalation rule would likely fix the larger
  cluster; it was not added because it was found by looking at test errors.
- **Urgency is mostly derived from intent.** A security-sensitive refund question is P3 unless the
  wording or the classifier signals P1.
- **Checkpoint history.** LangGraph checkpoints the graph input before the redaction node runs. In
  production, redact before invoking the graph, or use a checkpointer with encryption and a short TTL.
- **Claude path not evaluated in CI** (it costs money per run). `triage run` and the graph accept a
  Claude classifier and drafter; the claims guard and the "unsure only" routing apply to them.
- **English only**; the BM25 help-centre search has no synonyms or embeddings.
