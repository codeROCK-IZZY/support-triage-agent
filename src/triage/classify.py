"""Intent classifier: TF-IDF (words + character n-grams) and logistic regression, then calibrated.

Calibration matters more than raw accuracy: the policy auto-answers only above a confidence threshold, so
"0.9" has to mean right about 90% of the time *on wording the model has never seen*. Confidence is
therefore calibrated on out-of-fold predictions from cross-validation grouped by source phrasing (each
fold holds out whole phrasings), with temperature scaling. A random split calibrates on near-copies of
the training text; the evaluation compares the two (on this data the difference turned out small).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline


@dataclass
class Prediction:
    intent: str
    confidence: float
    top: list[tuple[str, float]]


def make_pipeline(c: float = 8.0) -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(alpha=1 / c, max_iter=2000)),
        ]
    )


def softmax_t(probs: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / t
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)  # type: ignore[no-any-return]


def fit_temperature(probs: np.ndarray, y_idx: np.ndarray) -> float:
    """Temperature that minimises negative log-likelihood on held-out predictions."""
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.3, 6.0, 115):
        p = softmax_t(probs, float(t))[np.arange(len(y_idx)), y_idx]
        nll = float(-np.log(np.clip(p, 1e-12, 1.0)).mean())
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


class IntentModel:
    """``calibration``: "grouped" (default), "random" (the common shortcut) or "none"."""

    def __init__(self, calibration: str = "grouped", folds: int = 5):
        self.calibration = calibration
        self.folds = folds
        self.pipe = make_pipeline()
        self.temperature = 1.0
        self.oof_probs: np.ndarray | None = None

    def fit(self, texts: list[str], labels: list[str], groups: list[str]) -> IntentModel:
        if self.calibration != "none":
            cv = GroupKFold(self.folds) if self.calibration == "grouped" else KFold(self.folds, shuffle=True, random_state=0)
            kw = {"groups": groups} if self.calibration == "grouped" else {}
            raw = cross_val_predict(make_pipeline(), texts, labels, cv=cv, method="predict_proba", **kw)
            classes = sorted(set(labels))
            y_idx = np.array([classes.index(y) for y in labels])
            self.temperature = fit_temperature(raw, y_idx)
            self.oof_probs = softmax_t(raw, self.temperature)
        self.pipe.fit(texts, labels)
        return self

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.pipe.classes_]

    def proba(self, texts: list[str]) -> np.ndarray:
        return softmax_t(self.pipe.predict_proba(texts), self.temperature)

    def predict(self, text: str) -> Prediction:
        return self.predict_many([text])[0]

    def predict_many(self, texts: list[str]) -> list[Prediction]:
        return to_predictions(self.proba(texts), self.classes)


def to_predictions(probs: np.ndarray, classes: list[str]) -> list[Prediction]:
    out = []
    for row in probs:
        order = np.argsort(-row)
        top = [(classes[i], float(row[i])) for i in order[:3]]
        out.append(Prediction(top[0][0], top[0][1], top))
    return out


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    conf = np.array(confidences)
    ok = np.array(correct, dtype=float)
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        mask = (conf > lo) & (conf <= lo + 1 / bins)
        if mask.any():
            ece += mask.mean() * abs(ok[mask].mean() - conf[mask].mean())
    return float(ece)
