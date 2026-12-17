"""LLM backends behind one interface: local Ollama, Claude (Bedrock or the Anthropic API), fakes.

Every call asks for JSON that matches a schema, so the generator and the judge parse the same
way on every backend. Ollama gets the schema as ``format``; Claude gets it as structured output
(``output_config.format``).

Claude on Bedrock goes through ``AnthropicBedrockMantle`` with the SDK's client-side
``BetaRefusalFallbackMiddleware`` (Bedrock has no server-side ``fallbacks``). Model names are kept
bare (``claude-opus-5-5``) in results and reports; only the request carries ``anthropic.`` ids.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResult:
    data: dict[str, Any] | None  # parsed JSON, or None when the output was not valid JSON
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None  # refusal / invalid JSON / transport error: never a silent pass


class LLM(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 1024
                      ) -> LLMResult: ...


def _parse(text: str) -> tuple[dict | None, str | None]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(data, dict):
        return None, "JSON is not an object"
    return data, None


class OllamaLLM:
    """A local model served by Ollama (http://localhost:11434). Temperature 0 for repeatability."""

    def __init__(self, model: str, host: str | None = None, client=None, timeout: float = 300,
                 num_ctx: int = 16384):
        import httpx

        self.model = model
        # Ollama's default context (4096) silently drops the start of a longer prompt - the
        # system prompt first - so set it explicitly and treat a full context as an error.
        self.num_ctx = num_ctx
        self.name = f"ollama/{model}"
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 1024
                      ) -> LLMResult:
        t = time.perf_counter()
        try:
            r = self._client.post(f"{self.host}/api/chat", json={
                "model": self.model, "stream": False, "format": schema,
                "options": {"temperature": 0, "num_predict": max_tokens, "seed": 7,
                            "num_ctx": self.num_ctx},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
            })
            r.raise_for_status()
        except Exception as e:  # noqa: BLE001 - reported, never swallowed
            return LLMResult(None, "", self.name, latency_s=time.perf_counter() - t,
                             error=f"ollama: {e}")
        body = r.json()
        text = body.get("message", {}).get("content", "")
        data, err = _parse(text)
        prompt_tokens = body.get("prompt_eval_count", 0)
        if prompt_tokens + max_tokens > self.num_ctx:
            data, err = None, (f"context full ({prompt_tokens} prompt tokens, "
                               f"num_ctx {self.num_ctx})")
        return LLMResult(data, text, self.name, prompt_tokens,
                         body.get("eval_count", 0), time.perf_counter() - t, err)


BEDROCK_FALLBACK = "claude-opus-4-8"
_BEDROCK_IDS = ("anthropic.", "global.anthropic.", "us.anthropic.", "eu.anthropic.", "arn:")


class ClaudeLLM:
    """Claude through Bedrock (default) or the Anthropic API.

    ``effort`` maps to ``output_config.effort``; thinking stays adaptive (it cannot be turned off
    on Claude Opus 5.5), so effort is the cost lever.
    """

    def __init__(self, model: str = "claude-opus-5-5", provider: str = "bedrock",
                 effort: str = "low", region: str | None = None, client=None):
        self.model = model
        self.provider = provider
        self.effort = effort
        self.name = f"{provider}/{model}"
        self._client = client or self._make_client(region)

    def _make_client(self, region: str | None):
        import anthropic

        if self.provider == "anthropic":
            return anthropic.Anthropic()
        if self.provider != "bedrock":
            raise ValueError(f"unknown provider {self.provider!r}")
        region = region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        if not region:
            raise ValueError("Bedrock needs AWS_REGION (e.g. eu-north-1)")
        fallback = os.getenv("AFTERCARE_BEDROCK_FALLBACK_MODEL") or BEDROCK_FALLBACK
        return anthropic.AnthropicBedrockMantle(
            aws_region=region,
            aws_profile=os.getenv("AWS_PROFILE") or None,
            middleware=[anthropic.BetaRefusalFallbackMiddleware(
                [{"model": self._request_model(fallback)}])],
        )

    def _request_model(self, model: str) -> str:
        if self.provider == "bedrock" and not model.startswith(_BEDROCK_IDS):
            return "anthropic." + model
        return model

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 4096
                      ) -> LLMResult:
        t = time.perf_counter()
        params: dict[str, Any] = {
            "model": self._request_model(self.model),
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": self.effort,
                              "format": {"type": "json_schema", "schema": schema}},
        }
        if self.provider == "anthropic":
            params |= {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            resp = self._client.beta.messages.create(**params)
        except Exception as e:  # noqa: BLE001 - reported, never swallowed
            return LLMResult(None, "", self.name, latency_s=time.perf_counter() - t,
                             error=f"{type(e).__name__}: {e}")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        usage = getattr(resp, "usage", None)
        res = LLMResult(None, text, self.name,
                        getattr(usage, "input_tokens", 0) or 0,
                        getattr(usage, "output_tokens", 0) or 0,
                        time.perf_counter() - t)
        if resp.stop_reason == "refusal":
            res.error = "refusal"
        elif resp.stop_reason == "max_tokens":
            res.error = "max_tokens"
        else:
            res.data, res.error = _parse(text)
        return res


class FakeLLM:
    """Test double: ``responder(system, user) -> dict`` (or a str for invalid JSON)."""

    def __init__(self, responder: Callable[[str, str], dict | str], name: str = "fake"):
        self.responder = responder
        self.name = name
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 1024
                      ) -> LLMResult:
        self.calls.append((system, user))
        out = self.responder(system, user)
        text = out if isinstance(out, str) else json.dumps(out)
        data, err = _parse(text)
        return LLMResult(data, text, self.name, len(user) // 4, len(text) // 4, 0.0, err)


class ConverseLLM:
    """Any Bedrock text model (Amazon Nova, Mistral, ...) through the model-neutral Converse API.

    JSON output is obtained by offering exactly one tool whose input schema is the wanted schema
    and requiring the model to call it (``toolChoice: any``); the tool input *is* the answer.
    A model that answers in text instead is parsed as JSON, and fails loudly if it is not.
    """

    TOOL = "respond"

    def __init__(self, model: str, region: str | None = None, client=None):
        self.model = model
        self.name = f"converse/{model}"
        if client is None:
            import boto3

            region = region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
            if not region:
                raise ValueError("Bedrock needs AWS_REGION (e.g. eu-north-1)")
            client = boto3.client("bedrock-runtime", region_name=region)
        self._client = client

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 1024
                      ) -> LLMResult:
        t = time.perf_counter()
        try:
            resp = self._client.converse(
                modelId=self.model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": max_tokens, "temperature": 0},
                toolConfig={
                    "tools": [{"toolSpec": {"name": self.TOOL,
                                            "description": "Return the answer in this format.",
                                            "inputSchema": {"json": schema}}}],
                    "toolChoice": {"any": {}},
                },
            )
        except Exception as e:  # noqa: BLE001 - reported, never swallowed
            return LLMResult(None, "", self.name, latency_s=time.perf_counter() - t,
                             error=f"{type(e).__name__}: {e}")
        usage = resp.get("usage", {})
        res = LLMResult(None, "", self.name, usage.get("inputTokens", 0),
                        usage.get("outputTokens", 0), time.perf_counter() - t)
        blocks = resp.get("output", {}).get("message", {}).get("content", [])
        for b in blocks:
            if "toolUse" in b and b["toolUse"].get("name") == self.TOOL:
                data = b["toolUse"].get("input")
                res.text = json.dumps(data, ensure_ascii=False)
                if isinstance(data, dict):
                    res.data = data
                else:
                    res.error = "tool input is not an object"
                return res
        res.text = "".join(b.get("text", "") for b in blocks)
        if resp.get("stopReason") == "max_tokens":
            res.error = "max_tokens"
        else:
            res.data, res.error = _parse(res.text)
        return res


class MantleLLM:
    """Open-weight models on Amazon Bedrock through its OpenAI-compatible Mantle endpoint.

    POST https://bedrock-mantle.<region>.api.aws/v1/chat/completions, SigV4-signed (service
    ``bedrock-mantle``) with the standard AWS credential chain; JSON via ``response_format``
    ``json_schema`` (strict). The payload hash must also be sent as ``x-amz-content-sha256``:
    without it the endpoint never answers (observed: the request hangs until the timeout).
    """

    def __init__(self, model: str, region: str | None = None, http=None, credentials=None,
                 timeout: float = 120):
        import httpx

        self.model = model
        self.name = f"mantle/{model}"
        self.region = region or os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
        if not self.region:
            raise ValueError("Bedrock needs AWS_REGION (e.g. eu-north-1)")
        self.url = f"https://bedrock-mantle.{self.region}.api.aws/v1/chat/completions"
        self._http = http or httpx.Client(timeout=timeout)
        self._credentials = credentials

    def _creds(self):
        if self._credentials is None:
            import boto3

            c = boto3.Session(profile_name=os.getenv("AWS_PROFILE") or None).get_credentials()
            if c is None:
                raise RuntimeError("no AWS credentials (set AWS_PROFILE)")
            self._credentials = c
        get = getattr(self._credentials, "get_frozen_credentials", None)
        return get() if get else self._credentials

    def _signed_headers(self, body: bytes) -> dict:
        import hashlib

        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        headers = {"content-type": "application/json",
                   "x-amz-content-sha256": hashlib.sha256(body).hexdigest()}
        req = AWSRequest(method="POST", url=self.url, data=body, headers=headers)
        SigV4Auth(self._creds(), "bedrock-mantle", self.region).add_auth(req)
        return dict(req.headers.items())

    def complete_json(self, system: str, user: str, schema: dict, max_tokens: int = 1024
                      ) -> LLMResult:
        t = time.perf_counter()
        body = json.dumps({
            "model": self.model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "output", "schema": schema,
                                                "strict": True}},
        }).encode()
        try:
            r = self._http.post(self.url, content=body, headers=self._signed_headers(body))
        except Exception as e:  # noqa: BLE001 - reported, never swallowed
            return LLMResult(None, "", self.name, latency_s=time.perf_counter() - t,
                             error=f"{type(e).__name__}: {e}")
        latency = time.perf_counter() - t
        if r.status_code != 200:
            return LLMResult(None, "", self.name, latency_s=latency,
                             error=f"HTTP {r.status_code}: {r.text[:300]}")
        j = r.json()
        usage = j.get("usage") or {}
        choice = (j.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        res = LLMResult(None, text, self.name, usage.get("prompt_tokens", 0),
                        usage.get("completion_tokens", 0), latency)
        if choice.get("finish_reason") == "length":
            res.error = "max_tokens"
        else:
            res.data, res.error = _parse(text)
        return res


def make_llm(spec: str, effort: str = "low") -> LLM:
    """``ollama:qwen2.5:7b`` | ``mantle:<model>`` (open-weight models on Bedrock) |
    ``converse:<bedrock model id>`` (Nova, Mistral, ...) |
    ``bedrock:claude-opus-5-5`` | ``anthropic:claude-opus-5-5``."""
    kind, _, model = spec.partition(":")
    if kind == "ollama":
        return OllamaLLM(model)
    if kind == "converse":
        return ConverseLLM(model)
    if kind == "mantle":
        return MantleLLM(model)
    if kind in ("bedrock", "anthropic"):
        return ClaudeLLM(model, provider=kind, effort=effort)
    raise ValueError(f"unknown LLM spec {spec!r}")
