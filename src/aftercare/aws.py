"""AWS pieces: the SageMaker endpoint (e5 embeddings + intent router), Titan embeddings, signing.

The deployed assistant (lambda_handler.py) is:
  question --SageMaker serverless endpoint (multilingual-e5-base + router)--> vector + intent
           --hybrid retrieval over the bundled corpus--> excerpts
           --open-weight LLM on Bedrock (Mantle endpoint)--> answer
Everything reads AWS_REGION and the standard AWS credential chain; nothing here holds secrets.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import numpy as np

TITAN_MODEL = "amazon.titan-embed-text-v2:0"


def _region() -> str:
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    if not region:
        raise ValueError("set AWS_REGION (e.g. eu-north-1)")
    return region


class TitanEmbedder:
    """Amazon Titan Text Embeddings V2 (multilingual), 1024-d, normalised by the service."""

    def __init__(self, model: str = TITAN_MODEL, dimensions: int = 1024, client=None):
        self.model = model
        self.dimensions = dimensions
        self.name = f"titan-v2-{dimensions}"
        if client is None:
            import boto3

            client = boto3.client("bedrock-runtime", region_name=_region())
        self._client = client

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        # Titan v2 has no query/passage prefixes; `kind` is accepted for the Embedder protocol
        out = []
        for t in texts:
            r = self._client.invoke_model(
                modelId=self.model, contentType="application/json", accept="application/json",
                body=json.dumps({"inputText": t[:40000], "dimensions": self.dimensions,
                                 "normalize": True}),
            )
            out.append(json.loads(r["body"].read())["embedding"])
        return np.asarray(out, dtype=np.float32)


class SageMakerE5:
    """The SageMaker endpoint serving multilingual-e5-base + the router head (one call gives both).

    Its ``name`` equals the local E5Embedder's, so the passage vectors computed offline with
    sentence-transformers are reused as-is (the endpoint pools and normalises identically).
    """

    name = "multilingual-e5-base"

    def __init__(self, endpoint: str, client=None):
        self.endpoint = endpoint
        if client is None:
            import boto3

            client = boto3.client("sagemaker-runtime", region_name=_region())
        self._client = client

    def _call(self, texts: Sequence[str], kind: str) -> dict:
        r = self._client.invoke_endpoint(
            EndpointName=self.endpoint, ContentType="application/json",
            Accept="application/json", Body=json.dumps({"texts": list(texts), "kind": kind}))
        return json.loads(r["Body"].read())

    def embed(self, texts: Sequence[str], kind: str) -> np.ndarray:
        return np.asarray(self._call(texts, kind)["embeddings"], dtype=np.float32)

    def predict(self, texts: Sequence[str]) -> list[tuple[str, float]]:
        body = self._call(texts, "query")
        return list(zip(body["intents"], body["probabilities"], strict=True))

    def predict_with_vectors(self, texts: Sequence[str]):
        body = self._call(texts, "query")
        preds = list(zip(body["intents"], body["probabilities"], strict=True))
        return preds, np.asarray(body["embeddings"], dtype=np.float32)


def call_function_url(url: str, payload: dict, region: str | None = None,
                      profile: str | None = None, http=None) -> dict:
    """POST to the assistant's Lambda function URL with a SigV4 signature (auth type AWS_IAM)."""
    import boto3
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    session = boto3.Session(profile_name=profile or os.getenv("AWS_PROFILE") or None)
    creds = session.get_credentials()
    if creds is None:
        raise RuntimeError("no AWS credentials: run `aws configure --profile ...` "
                           "or set AWS_PROFILE")
    body = json.dumps(payload)
    req = AWSRequest(method="POST", url=url, data=body,
                     headers={"content-type": "application/json"})
    SigV4Auth(creds.get_frozen_credentials(), "lambda", region or _region()).add_auth(req)
    if http is None:
        import httpx

        http = httpx.Client(timeout=120)
    r = http.post(url, content=body, headers=dict(req.headers))
    try:
        body = r.json()
    except ValueError:  # e.g. a Lambda that failed to start returns a plain-text error
        body = {"error": r.text[:500] or "(empty body)"}
    return {"status": r.status_code, **(body if isinstance(body, dict) else {"body": body})}
