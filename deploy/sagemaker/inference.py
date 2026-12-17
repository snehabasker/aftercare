"""SageMaker inference handler for the aftercare intent router (scikit-learn framework container).

The router is multinomial logistic regression over Titan v2 embeddings. Its weights ship as
plain JSON (models/router-titan-v2-1024.json, exported by EmbeddingRouter.save), and this file
scores them with the standard library only, so the endpoint does not depend on the container's
scikit-learn or numpy version. Python 3.9 syntax: the 1.2-1 image runs Python 3.9 (a test
compiles this file for 3.9).

Request:  {"embeddings": [[...1024 floats...], ...]}
Response: {"intents": ["defect_guarantee", ...], "probabilities": [0.93, ...], "classes": [...]}
"""

from __future__ import annotations

import json
import math
import os

JSON = "application/json"
MAX_ROWS = 64


class Router:
    def __init__(self, classes, coef, intercept):
        self.classes = classes
        self.coef = coef
        self.intercept = intercept
        self.dim = len(coef[0])

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["classes"], d["coef"], d["intercept"])

    def predict(self, vec):
        if len(vec) != self.dim:
            raise ValueError("embedding has %d dimensions, expected %d" % (len(vec), self.dim))
        logits = [sum(w * x for w, x in zip(row, vec)) + b
                  for row, b in zip(self.coef, self.intercept)]
        top = max(logits)
        exps = [math.exp(z - top) for z in logits]
        total = sum(exps)
        best = max(range(len(exps)), key=lambda i: exps[i])
        return self.classes[best], exps[best] / total


def model_fn(model_dir):
    return Router.load(os.path.join(model_dir, "model.json"))


def input_fn(body, content_type=JSON):
    if not content_type.startswith(JSON):
        raise ValueError("unsupported content type %r; send %s" % (content_type, JSON))
    payload = json.loads(body)
    rows = payload.get("embeddings") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected {"embeddings": [[...], ...]}')
    if len(rows) > MAX_ROWS:
        raise ValueError("at most %d embeddings per request" % MAX_ROWS)
    return rows


def predict_fn(rows, model):
    preds = [model.predict(r) for r in rows]
    return {"intents": [p[0] for p in preds], "probabilities": [p[1] for p in preds],
            "classes": model.classes}


def output_fn(prediction, accept=JSON):
    if accept not in (JSON, "*/*"):
        raise ValueError("unsupported accept type %r; use %s" % (accept, JSON))
    return json.dumps(prediction), JSON
