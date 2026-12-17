"""SageMaker inference handler: multilingual-e5-base embeddings + the intent router, one endpoint.

Runs in the AWS Hugging Face PyTorch inference container (torch + transformers provided). The
model archive (built by `aftercare package router`) holds:

    model.tar.gz
    ├── e5/            intfloat/multilingual-e5-base (config, tokenizer, safetensors weights)
    ├── router.json    logistic-regression head trained on e5 query embeddings (English only)
    └── code/inference.py

Embeddings are computed exactly like sentence-transformers does for this model (mean pooling
over the attention mask, then L2 normalisation, "query: " / "passage: " prefixes), so they match
the passage vectors computed offline (a slow test compares it with sentence-transformers).

Request:  {"texts": ["..."], "kind": "query"}            (kind: query | passage)
Response: {"embeddings": [[...768...]], "intents": [...], "probabilities": [...]}
          intents/probabilities only for kind=query
"""

from __future__ import annotations

import json
import math
import os

JSON = "application/json"
MAX_TEXTS = 32
MAX_TOKENS = 512


class Router:
    def __init__(self, classes, coef, intercept):
        self.classes, self.coef, self.intercept = classes, coef, intercept

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["classes"], d["coef"], d["intercept"])

    def predict(self, vec):
        logits = [sum(w * x for w, x in zip(row, vec)) + b
                  for row, b in zip(self.coef, self.intercept)]
        top = max(logits)
        exps = [math.exp(z - top) for z in logits]
        best = max(range(len(exps)), key=lambda i: exps[i])
        return self.classes[best], exps[best] / sum(exps)


class Model:
    def __init__(self, model_dir):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "e5"))
        self.enc = AutoModel.from_pretrained(os.path.join(model_dir, "e5")).eval()
        self.router = Router.load(os.path.join(model_dir, "router.json"))

    def embed(self, texts, kind):
        prefix = "query: " if kind == "query" else "passage: "
        batch = self.tok([prefix + t for t in texts], padding=True, truncation=True,
                         max_length=MAX_TOKENS, return_tensors="pt")
        with self.torch.no_grad():
            hidden = self.enc(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return self.torch.nn.functional.normalize(pooled, p=2, dim=1).tolist()


def model_fn(model_dir):
    return Model(model_dir)


def input_fn(body, content_type=JSON):
    if not content_type.startswith(JSON):
        raise ValueError("unsupported content type %r; send %s" % (content_type, JSON))
    payload = json.loads(body)
    texts = payload.get("texts") if isinstance(payload, dict) else None
    kind = payload.get("kind", "query") if isinstance(payload, dict) else None
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError('expected {"texts": ["..."], "kind": "query"}')
    if len(texts) > MAX_TEXTS:
        raise ValueError("at most %d texts per request" % MAX_TEXTS)
    if kind not in ("query", "passage"):
        raise ValueError("kind must be query or passage")
    return {"texts": texts, "kind": kind}


def predict_fn(data, model):
    vecs = model.embed(data["texts"], data["kind"])
    out = {"embeddings": vecs}
    if data["kind"] == "query":
        preds = [model.router.predict(v) for v in vecs]
        out["intents"] = [p[0] for p in preds]
        out["probabilities"] = [p[1] for p in preds]
    return out


def output_fn(prediction, accept=JSON):
    if accept not in (JSON, "*/*"):
        raise ValueError("unsupported accept type %r; use %s" % (accept, JSON))
    # The Hugging Face inference toolkit sends output_fn's return value as the body. Returning
    # (body, content_type) - the scikit-learn container's convention - gets the tuple itself
    # serialised: the client receives ["{...}", "application/json"]. Found on the live endpoint.
    return json.dumps(prediction)
