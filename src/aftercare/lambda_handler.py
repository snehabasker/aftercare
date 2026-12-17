"""AWS Lambda entry point: the deployed assistant behind a Lambda function URL (IAM auth).

Request body:  {"question": "...", "lang": "fr" (optional), "session_id": "..." (optional)}
Response body: {"intent", "intent_probability", "handover", "answer", "citations", "variant",
                "lang", "model", "latency_ms"}

Every request writes one JSON log line (no question text: only ids, intent, variant, outcome,
tokens, latency) so CloudWatch Logs Insights can compare A/B variants. The variant is a
deterministic hash of session_id, so a customer stays in one arm.

Environment: AWS_REGION (set by Lambda), AFTERCARE_ROUTER_ENDPOINT (the SageMaker endpoint serving
multilingual-e5-base + the router), AFTERCARE_LLM (default mantle:qwen.qwen3-235b-a22b-2507),
AFTERCARE_AB ("hybrid,dense": the retrieval method per arm; one value = no experiment).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from .assistant import HANDOVER_TEXT, answer
from .judge import detect_lang

_STATE: dict = {}
ROOT = Path(__file__).resolve().parent / "bundle"  # corpus + e5 passage vectors


def _state() -> dict:
    """Built once per Lambda container (cold start), reused across invocations."""
    if not _STATE:
        from .aws import SageMakerE5
        from .corpus import load_corpus
        from .llm import make_llm
        from .retrieval import Retriever

        e5 = SageMakerE5(os.environ["AFTERCARE_ROUTER_ENDPOINT"])
        # passage vectors come from the bundle (same model, computed offline):
        # a cold start embeds nothing
        _STATE["retriever"] = Retriever(load_corpus(ROOT / "corpus.jsonl"), e5,
                                        cache_dir=ROOT / "emb")
        _STATE["router"] = e5
        _STATE["llm"] = make_llm(os.getenv("AFTERCARE_LLM", "mantle:qwen.qwen3-235b-a22b-2507"),
                                 effort=os.getenv("AFTERCARE_EFFORT", "low"))
    return _STATE


def assign_variant(session_id: str, arms: list[str]) -> str:
    h = int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16)
    return arms[h % len(arms)]


def _response(status: int, body: dict) -> dict:
    return {"statusCode": status, "headers": {"content-type": "application/json"},
            "body": json.dumps(body, ensure_ascii=False)}


def handler(event, context):  # noqa: ARG001 - Lambda signature
    t = time.perf_counter()
    try:
        raw = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            import base64

            raw = base64.b64decode(raw).decode("utf-8")
        req = json.loads(raw)
        question = str(req.get("question", "")).strip()
    except (ValueError, AttributeError):
        return _response(400, {"error": "body must be JSON with a 'question'"})
    if not question or len(question) > 2000:
        return _response(400, {"error": "'question' must be 1-2000 characters"})
    lang = req.get("lang") or detect_lang(question) or "en"
    if lang not in HANDOVER_TEXT:
        return _response(400, {"error": f"unsupported language {lang!r}"})
    session = str(req.get("session_id") or hashlib.sha256(question.encode()).hexdigest())
    arms = [a.strip() for a in os.getenv("AFTERCARE_AB", "hybrid").split(",") if a.strip()]
    variant = assign_variant(session, arms)

    st = _state()
    router = st["router"]
    if hasattr(router, "predict_with_vectors"):  # one endpoint call: intent + query vector
        preds, vecs = router.predict_with_vectors([question])
        (intent, prob), qvec = preds[0], vecs[0]
    else:
        (intent, prob), qvec = router.predict([question])[0], None
    a = answer(question, lang, "live", st["llm"], st["retriever"], intent=intent,
               method=variant, query_vec=qvec if variant != "bm25" else None)
    latency_ms = round((time.perf_counter() - t) * 1000)
    print(json.dumps({"event": "answer", "variant": variant, "lang": lang, "intent": intent,
                      "intent_probability": round(prob, 3), "handover": a.handover,
                      "n_citations": len(a.citations), "error": a.error,
                      "input_tokens": a.input_tokens, "output_tokens": a.output_tokens,
                      "latency_ms": latency_ms}))
    if a.error:
        return _response(502, {"error": "the model call failed", "detail": a.error,
                               "variant": variant})
    return _response(200, {"intent": intent, "intent_probability": prob,
                           "handover": a.handover, "answer": a.answer,
                           "citations": a.citations, "variant": variant, "lang": lang,
                           "model": a.model, "latency_ms": latency_ms})
