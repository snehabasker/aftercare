"""Intent routing: which team / flow a post-purchase message belongs to.

Two routers:

* ``EmbeddingRouter`` - multinomial logistic regression on multilingual sentence embeddings,
  trained on **English** examples only. Scoring it on the five-language benchmark measures
  zero-shot cross-lingual transfer. Its weights export to plain JSON, which is what the
  SageMaker endpoint serves (deploy/sagemaker/inference.py, no sklearn at inference time).
* ``LLMRouter`` - zero-shot classification by an LLM, as the baseline.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .assistant import INTENTS
from .llm import LLM
from .retrieval import Embedder

ROUTER_PROMPT_VERSION = "router-v1"


def load_train(path: Path) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                texts.append(r["text"])
                labels.append(r["intent"])
    return texts, labels


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class EmbeddingRouter:
    def __init__(self, embedder: Embedder, C: float = 10.0):
        self.embedder = embedder
        self.C = C
        self.classes: list[str] = []
        self.coef: np.ndarray | None = None
        self.intercept: np.ndarray | None = None

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> EmbeddingRouter:
        from sklearn.linear_model import LogisticRegression

        x = self.embedder.embed(list(texts), "query")
        clf = LogisticRegression(C=self.C, max_iter=2000)
        clf.fit(x, list(labels))
        self.classes = [str(c) for c in clf.classes_]
        coef, intercept = clf.coef_, clf.intercept_
        if len(self.classes) == 2:
            # binary LR has one weight row for P(class 1) = sigmoid(w.x + b); the softmax
            # over rows [0, w] gives exactly that, so every consumer can use one formula
            coef = np.vstack([np.zeros_like(coef[0]), coef[0]])
            intercept = np.array([0.0, intercept[0]])
        self.coef, self.intercept = coef, intercept
        return self

    def predict_proba_vectors(self, x: np.ndarray) -> np.ndarray:
        if self.coef is None:
            raise RuntimeError("router is not fitted")
        return softmax(x @ self.coef.T + self.intercept)

    def predict(self, texts: Sequence[str]) -> list[tuple[str, float]]:
        p = self.predict_proba_vectors(self.embedder.embed(list(texts), "query"))
        return [(self.classes[i], float(p[j, i])) for j, i in enumerate(p.argmax(axis=1))]

    def to_json(self) -> dict:
        assert self.coef is not None and self.intercept is not None
        return {"embedder": self.embedder.name, "classes": self.classes,
                "coef": self.coef.tolist(), "intercept": self.intercept.tolist()}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, embedder: Embedder) -> EmbeddingRouter:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d["embedder"] != embedder.name:
            raise ValueError(f"router was trained on {d['embedder']}, not {embedder.name}")
        r = cls(embedder)
        r.classes, r.coef, r.intercept = d["classes"], np.array(d["coef"]), np.array(d["intercept"])
        return r


ROUTER_SYSTEM = """Classify a customer message sent to an online marketplace's after-sales \
assistant into exactly one intent:

- defect_guarantee: the product is faulty, broken or not as described; legal guarantee; repair, \
replacement or refund from the seller.
- return_withdrawal: the customer changed their mind or wants to send back / cancel an online \
purchase; refunds after a return.
- commercial_guarantee: manufacturer or extended warranties, protection plans, paid add-ons.
- repair_after_guarantee: repair of an older product whose guarantee has ended; spare parts, \
repair shops, repair quotes.
- delivery_payment: late, missing or damaged deliveries, unordered goods, payment fees.
- troubleshooting: how to use, set up, fix or maintain the product (no legal question).
- out_of_scope: anything else.

The message may be in any language."""

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": list(INTENTS)}},
    "required": ["intent"],
    "additionalProperties": False,
}


class LLMRouter:
    def __init__(self, llm: LLM):
        self.llm = llm

    def predict(self, texts: Sequence[str]) -> list[tuple[str, float]]:
        out = []
        for t in texts:
            res = self.llm.complete_json(ROUTER_SYSTEM, t, ROUTER_SCHEMA, max_tokens=64)
            intent = (res.data or {}).get("intent")
            # an unparseable answer routes to out_of_scope -> handover, the safe default
            out.append((intent if intent in INTENTS else "out_of_scope", 1.0 if res.data else 0.0))
        return out
