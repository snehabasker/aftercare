from __future__ import annotations

import ast
import importlib.util
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from aftercare import lambda_handler
from aftercare.aws import SageMakerE5, TitanEmbedder
from aftercare.labels import label_interactive
from aftercare.llm import ClaudeLLM, FakeLLM, OllamaLLM
from aftercare.retrieval import HashEmbedder
from aftercare.router import EmbeddingRouter, LLMRouter

REPO = Path(__file__).resolve().parents[1]
TRAIN = (["my kettle is broken and leaks", "the screen is defective"] * 3
         + ["I want to return my order", "send back the parcel for a refund"] * 3)
LABELS = ["defect_guarantee"] * 6 + ["return_withdrawal"] * 6


def _inference_module():
    spec = importlib.util.spec_from_file_location("inference", REPO / "deploy/sagemaker/inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_embedding_router_fit_save_load(tmp_path):
    r = EmbeddingRouter(HashEmbedder()).fit(TRAIN, LABELS)
    assert r.predict(["my kettle is broken"])[0][0] == "defect_guarantee"
    r.save(tmp_path / "r.json")
    r2 = EmbeddingRouter.load(tmp_path / "r.json", HashEmbedder())
    assert r2.predict(["return my order"])[0][0] == "return_withdrawal"

    class Other(HashEmbedder):
        name = "other"

    with pytest.raises(ValueError, match="trained on hash"):
        EmbeddingRouter.load(tmp_path / "r.json", Other())


class _FakeE5Model:
    """Stands in for inference.Model (torch + weights): same router, HashEmbedder vectors."""

    def __init__(self, inf, router_path):
        self.router = inf.Router.load(router_path)

    def embed(self, texts, kind):
        return HashEmbedder().embed(texts, kind).tolist()


def test_sagemaker_inference_router_matches_numpy_router(tmp_path):
    r = EmbeddingRouter(HashEmbedder()).fit(TRAIN, LABELS)
    r.save(tmp_path / "router.json")
    inf = _inference_module()
    model = _FakeE5Model(inf, tmp_path / "router.json")
    texts = ["kettle leaks", "return parcel"]
    out = inf.predict_fn(inf.input_fn(json.dumps({"texts": texts, "kind": "query"})), model)
    expected = r.predict_proba_vectors(HashEmbedder().embed(texts, "query"))
    assert out["intents"] == [r.classes[i] for i in expected.argmax(axis=1)]
    assert out["probabilities"] == pytest.approx(expected.max(axis=1).tolist())
    assert len(out["embeddings"]) == 2
    passages = inf.predict_fn(inf.input_fn(json.dumps({"texts": texts, "kind": "passage"})), model)
    assert set(passages) == {"embeddings"}  # no intents for passages


@pytest.mark.parametrize("body,match", [
    ({"instances": []}, "expected"),
    ({"texts": []}, "expected"),
    ({"texts": [1]}, "expected"),
    ({"texts": ["a"] * 33}, "at most"),
    ({"texts": ["a"], "kind": "document"}, "kind"),
])
def test_sagemaker_inference_rejects_bad_requests(body, match):
    inf = _inference_module()
    with pytest.raises(ValueError, match=match):
        inf.input_fn(json.dumps(body))


def test_sagemaker_inference_content_types():
    inf = _inference_module()
    with pytest.raises(ValueError, match="content type"):
        inf.input_fn("{}", "text/csv")
    # the HF toolkit sends the return value as the body: it must be the JSON object itself
    assert json.loads(inf.output_fn({"embeddings": [[0.1]]}, "*/*")) == {"embeddings": [[0.1]]}
    with pytest.raises(ValueError, match="accept"):
        inf.output_fn({}, "text/csv")


def test_inference_script_imports_only_what_the_hf_container_has():
    src = (REPO / "deploy/sagemaker/inference.py").read_text(encoding="utf-8")
    tree = ast.parse(src, feature_version=(3, 10))  # the image runs Python 3.10
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom) and n.module}
    assert imported <= {"__future__", "json", "math", "os", "torch", "transformers"}


@pytest.mark.slow
def test_sagemaker_inference_embeddings_match_sentence_transformers(tmp_path):
    """The endpoint's pooling must reproduce the offline passage vectors (same cache name)."""
    st = pytest.importorskip("sentence_transformers")
    from huggingface_hub import snapshot_download

    from aftercare.package import E5_FILES, E5_MODEL

    snap = Path(snapshot_download(E5_MODEL, allow_patterns=E5_FILES))
    (tmp_path / "e5").mkdir()
    for f in E5_FILES:
        (tmp_path / "e5" / f).write_bytes((snap / f).read_bytes())
    EmbeddingRouter(HashEmbedder()).fit(TRAIN, LABELS).save(tmp_path / "router.json")
    inf = _inference_module()
    model = inf.model_fn(str(tmp_path))
    texts = ["Le vendeur doit réparer le produit défectueux.", "Rückgabe innerhalb von 14 Tagen"]
    ours = np.asarray(model.embed(texts, "passage"))
    ref = st.SentenceTransformer(E5_MODEL).encode(["passage: " + t for t in texts],
                                                 normalize_embeddings=True)
    assert np.abs(ours - ref).max() < 1e-4


def test_package_router_bundles_e5_router_and_code(tmp_path):
    import tarfile

    from aftercare.package import E5_FILES, package_router

    e5 = tmp_path / "e5"
    e5.mkdir()
    for f in E5_FILES:
        (e5 / f).write_text("x")

    class E5Name(HashEmbedder):
        name = "multilingual-e5-base"

    EmbeddingRouter(E5Name()).fit(TRAIN, LABELS).save(tmp_path / "router.json")
    out = package_router(tmp_path / "router.json", tmp_path / "router.tar.gz", e5_dir=e5)
    names = set(tarfile.open(out).getnames())
    assert {"router.json", "code/inference.py"} <= names
    assert {f"e5/{f}" for f in E5_FILES} <= names

    EmbeddingRouter(HashEmbedder()).fit(TRAIN, LABELS).save(tmp_path / "hash.json")
    with pytest.raises(ValueError, match="multilingual-e5-base"):
        package_router(tmp_path / "hash.json", tmp_path / "x.tar.gz", e5_dir=e5)
    (e5 / "model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        package_router(tmp_path / "router.json", tmp_path / "x.tar.gz", e5_dir=e5)


def test_llm_router_defaults_unparseable_to_handover():
    r = LLMRouter(FakeLLM(lambda s, u: "nope"))
    assert r.predict(["hi"]) == [("out_of_scope", 0.0)]
    r = LLMRouter(FakeLLM(lambda s, u: {"intent": "made_up"}))
    assert r.predict(["hi"])[0][0] == "out_of_scope"


def test_ollama_sends_schema_and_parses():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": '{"intent": "x"}'},
                                         "prompt_eval_count": 10, "eval_count": 3})

    llm = OllamaLLM("m", host="http://ollama", client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = llm.complete_json("sys", "user", {"type": "object"})
    assert res.data == {"intent": "x"} and res.input_tokens == 10
    assert seen["format"] == {"type": "object"} and seen["options"]["temperature"] == 0
    assert seen["options"]["num_ctx"] == 16384


def test_ollama_full_context_is_an_error_not_a_silent_truncation():
    def handler(req):
        return httpx.Response(200, json={"message": {"content": "{}"}, "prompt_eval_count": 4000})

    llm = OllamaLLM("m", num_ctx=4096, client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = llm.complete_json("s", "u", {}, max_tokens=512)
    assert res.data is None and "context full" in res.error


def test_ollama_transport_error_is_reported():
    def handler(req):
        return httpx.Response(500, text="boom")

    llm = OllamaLLM("m", client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = llm.complete_json("s", "u", {})
    assert res.data is None and res.error.startswith("ollama")


class FakeMessages:
    def __init__(self, resp):
        self.resp = resp
        self.params = None

    def create(self, **params):
        self.params = params
        return self.resp


def _claude(resp, provider="bedrock"):
    msgs = FakeMessages(resp)
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    return ClaudeLLM("claude-opus-5-5", provider=provider, client=client), msgs


def _resp(text, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""),
                                    SimpleNamespace(type="text", text=text)],
                           stop_reason=stop, usage=SimpleNamespace(input_tokens=5, output_tokens=7))


def test_claude_bedrock_request_shape():
    llm, msgs = _claude(_resp('{"verdict": "correct", "reason": "r"}'))
    res = llm.complete_json("sys", "u", {"type": "object"})
    assert res.data == {"verdict": "correct", "reason": "r"}
    assert msgs.params["model"] == "anthropic.claude-opus-5-5"
    assert msgs.params["output_config"]["format"]["type"] == "json_schema"
    assert msgs.params["output_config"]["effort"] == "low"
    assert "fallbacks" not in msgs.params and "thinking" not in msgs.params
    assert res.model == "bedrock/claude-opus-5-5"  # recorded name stays bare


def test_claude_api_uses_server_side_fallback():
    llm, msgs = _claude(_resp("{}"), provider="anthropic")
    llm.complete_json("s", "u", {})
    assert msgs.params["model"] == "claude-opus-5-5"
    assert msgs.params["fallbacks"] == "default"


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_claude_refusal_and_truncation_are_errors(stop):
    llm, _ = _claude(_resp('{"a": 1}', stop))
    res = llm.complete_json("s", "u", {})
    assert res.data is None and res.error == stop


class FakeBody:
    def __init__(self, obj):
        self.obj = obj

    def read(self):
        return json.dumps(self.obj).encode()


def test_titan_and_sagemaker_clients():
    class Bedrock:
        def invoke_model(self, **kw):
            body = json.loads(kw["body"])
            assert kw["modelId"] == "amazon.titan-embed-text-v2:0" and body["normalize"]
            return {"body": FakeBody({"embedding": [0.6, 0.8]})}

    emb = TitanEmbedder(client=Bedrock(), dimensions=2)
    assert emb.embed(["a", "b"], "query").shape == (2, 2)

    calls = []

    class Runtime:
        def invoke_endpoint(self, **kw):
            body = json.loads(kw["Body"])
            calls.append(body)
            assert kw["EndpointName"] == "ep"
            out = {"embeddings": [[0.6, 0.8]] * len(body["texts"])}
            if body["kind"] == "query":
                out |= {"intents": ["troubleshooting"], "probabilities": [0.7]}
            return {"Body": FakeBody(out)}

    e5 = SageMakerE5("ep", client=Runtime())
    assert e5.name == "multilingual-e5-base"  # reuses the offline passage-vector cache
    assert e5.predict(["x"]) == [("troubleshooting", 0.7)]
    preds, vecs = e5.predict_with_vectors(["x"])
    assert preds == [("troubleshooting", 0.7)] and vecs.shape == (1, 2)
    assert e5.embed(["p1", "p2"], "passage").shape == (2, 2)
    assert [c["kind"] for c in calls] == ["query", "query", "passage"]


def test_lambda_handler(monkeypatch, retriever, capsys):
    class Router:
        def predict(self, texts):
            return [("defect_guarantee", 0.91)]

    llm = FakeLLM(lambda s, u: {"handover": False, "answer": "Two years.", "citations": ["SGD:10(1)"]})
    monkeypatch.setattr(lambda_handler, "_STATE", {"retriever": retriever, "router": Router(), "llm": llm})
    monkeypatch.setenv("AFTERCARE_AB", "hybrid,dense")
    q = "My secret blender question about the seller"
    r = lambda_handler.handler({"body": json.dumps({"question": q, "session_id": "s1"})}, None)
    body = json.loads(r["body"])
    assert r["statusCode"] == 200 and body["citations"] == ["SGD:10(1)"]
    assert body["variant"] == lambda_handler.assign_variant("s1", ["hybrid", "dense"])
    log = capsys.readouterr().out
    assert '"event": "answer"' in log and "secret" not in log  # no question text in logs
    assert lambda_handler.handler({"body": "not json"}, None)["statusCode"] == 400
    assert lambda_handler.handler({"body": json.dumps({"question": ""})}, None)["statusCode"] == 400
    assert lambda_handler.handler({"body": json.dumps({"question": "x", "lang": "pl"})},
                                  None)["statusCode"] == 400


def test_lambda_handler_uses_one_endpoint_call_and_its_query_vector(monkeypatch, retriever):
    seen = {}

    class E5:
        def predict_with_vectors(self, texts):
            return [("defect_guarantee", 0.8)], HashEmbedder().embed(texts, "query")

        def predict(self, texts):
            raise AssertionError("a second endpoint call")

    real_search = retriever.search

    def search(*a, **kw):
        seen["query_vec"] = kw.get("query_vec")
        return real_search(*a, **kw)

    monkeypatch.setattr(retriever, "search", search)
    llm = FakeLLM(lambda s, u: {"handover": False, "answer": "ok", "citations": []})
    monkeypatch.setattr(lambda_handler, "_STATE", {"retriever": retriever, "router": E5(), "llm": llm})
    monkeypatch.setenv("AFTERCARE_AB", "dense")
    r = lambda_handler.handler({"body": json.dumps({"question": "broken kettle"})}, None)
    assert r["statusCode"] == 200 and seen["query_vec"] is not None


def test_ab_assignment_is_sticky_and_balanced():
    arms = ["hybrid", "dense"]
    assert {lambda_handler.assign_variant("abc", arms) for _ in range(5)} == {
        lambda_handler.assign_variant("abc", arms)}
    share = sum(lambda_handler.assign_variant(f"s{i}", arms) == "hybrid" for i in range(2000)) / 2000
    assert 0.45 < share < 0.55


def test_terraform_security_invariants():
    tf = (REPO / "deploy/aws/main.tf").read_text(encoding="utf-8")
    assert re.search(r'authorization_type\s*=\s*"AWS_IAM"', tf)
    assert 'authorization_type = "NONE"' not in tf
    assert "block_public_policy     = true" in tf
    handler = re.search(r'handler\s*=\s*"([\w.]+)"', tf).group(1)
    module, func = handler.rsplit(".", 1)
    assert module == "aftercare.lambda_handler" and func == "handler"
    assert hasattr(lambda_handler, func)


def test_labelling_session(tmp_path, q_answerable):
    run = tmp_path / "run1"
    run.mkdir()
    rows = [
        {"qid": "q1", "lang": "en", "intent_pred": None, "handover": False,
         "answer": "The seller is liable for two years.", "citations": []},
        {"qid": "q1", "lang": "fr", "intent_pred": None, "handover": False,
         "answer": "Le vendeur est responsable pendant deux ans.", "citations": []},
        {"qid": "q1", "lang": "de", "intent_pred": None, "handover": True, "answer": "x",
         "citations": []},  # handed over: not in the judge's population
    ]
    (run / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "labels.jsonl"
    keys = iter(["x", "c", "q"])
    printed = io.StringIO()
    n = label_interactive(run, [q_answerable], out, langs=["en", "fr", "de"], limit=10,
                          input_fn=lambda _: next(keys), print_fn=lambda *a: print(*a, file=printed))
    assert n == 1
    assert "2 answers to label" in printed.getvalue()
    keys = iter(["i"])
    assert label_interactive(run, [q_answerable], out, langs=["en", "fr", "de"], limit=10,
                             input_fn=lambda _: next(keys), print_fn=lambda *a: None) == 1
    labels = [json.loads(x) for x in out.read_text("utf-8").splitlines()]
    assert {(r["lang"], r["label"]) for r in labels} == {("en", "correct"), ("fr", "incorrect")} or \
        {(r["lang"], r["label"]) for r in labels} == {("fr", "correct"), ("en", "incorrect")}
    assert np.isfinite(len(labels))


class FakeConverse:
    def __init__(self, resp):
        self.resp = resp
        self.kw = None

    def converse(self, **kw):
        self.kw = kw
        return self.resp


def test_converse_tool_output_is_the_json():
    from aftercare.llm import ConverseLLM

    client = FakeConverse({"output": {"message": {"content": [
        {"toolUse": {"name": "respond", "input": {"intent": "troubleshooting"}}}]}},
        "usage": {"inputTokens": 12, "outputTokens": 4}, "stopReason": "tool_use"})
    llm = ConverseLLM("amazon.nova-lite", client=client)
    res = llm.complete_json("sys", "hi", {"type": "object"})
    assert res.data == {"intent": "troubleshooting"} and res.input_tokens == 12
    assert client.kw["toolConfig"]["toolChoice"] == {"any": {}}
    assert client.kw["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"] == {"type": "object"}
    assert client.kw["inferenceConfig"]["temperature"] == 0


def test_converse_text_fallback_and_errors():
    from aftercare.llm import ConverseLLM

    ok = ConverseLLM("m", client=FakeConverse({"output": {"message": {"content": [
        {"text": '{"a": 1}'}]}}, "stopReason": "end_turn"}))
    assert ok.complete_json("s", "u", {}).data == {"a": 1}
    bad = ConverseLLM("m", client=FakeConverse({"output": {"message": {"content": [
        {"text": "sure!"}]}}, "stopReason": "end_turn"}))
    assert bad.complete_json("s", "u", {}).error.startswith("invalid JSON")

    class Boom:
        def converse(self, **kw):
            raise RuntimeError("AccessDeniedException")

    res = ConverseLLM("m", client=Boom()).complete_json("s", "u", {})
    assert res.data is None and "AccessDenied" in res.error


def test_mantle_signs_with_payload_hash_and_parses():
    import hashlib

    from botocore.credentials import Credentials

    from aftercare.llm import MantleLLM

    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["headers"] = req.headers
        seen["body"] = json.loads(req.content)
        seen["sha"] = hashlib.sha256(req.content).hexdigest()
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": '{"verdict": "correct"}'}}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 4}})

    llm = MantleLLM("qwen.qwen3-32b", region="eu-north-1",
                    http=httpx.Client(transport=httpx.MockTransport(handler)),
                    credentials=Credentials("AKIDEXAMPLE", "secret"))
    res = llm.complete_json("sys", "u", {"type": "object"})
    assert res.data == {"verdict": "correct"} and res.input_tokens == 9
    # the endpoint hangs without the payload hash header; it must match the body sent
    assert seen["headers"]["x-amz-content-sha256"] == seen["sha"]
    assert "bedrock-mantle" in seen["headers"]["authorization"]
    assert seen["body"]["response_format"]["json_schema"]["strict"] is True
    assert seen["body"]["temperature"] == 0


def test_mantle_errors_are_reported():
    from botocore.credentials import Credentials

    from aftercare.llm import MantleLLM

    def forbidden(req):
        return httpx.Response(403, json={"error": {"message": "not available for this account"}})

    llm = MantleLLM("m", region="eu-north-1", credentials=Credentials("a", "b"),
                    http=httpx.Client(transport=httpx.MockTransport(forbidden)))
    res = llm.complete_json("s", "u", {})
    assert res.data is None and "HTTP 403" in res.error

    def truncated(req):
        return httpx.Response(200, json={"choices": [{"finish_reason": "length",
                                                      "message": {"content": '{"a": '}}]})

    llm = MantleLLM("m", region="eu-north-1", credentials=Credentials("a", "b"),
                    http=httpx.Client(transport=httpx.MockTransport(truncated)))
    assert llm.complete_json("s", "u", {}).error == "max_tokens"


def test_linux_wheels_cmd_falls_back_to_uv_without_pip(tmp_path, monkeypatch):
    from aftercare import package

    pip_cmd = package.linux_wheels_cmd(tmp_path, has_pip=True)
    assert pip_cmd[1:4] == ["-m", "pip", "install"] and "manylinux2014_x86_64" in pip_cmd
    uv_cmd = package.linux_wheels_cmd(tmp_path, has_pip=False, uv="uv")
    assert uv_cmd[:3] == ["uv", "pip", "install"] and "x86_64-manylinux2014" in uv_cmd
    assert all(d in uv_cmd for d in package.LAMBDA_DEPS)
    monkeypatch.setattr(package.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="pip or uv"):
        package.linux_wheels_cmd(tmp_path, has_pip=False)


def test_terraform_does_not_reupload_or_collide():
    tf = (REPO / "deploy/aws/main.tf").read_text(encoding="utf-8")
    obj = re.search(r'resource "aws_s3_object" "router" \{(.*?)\n\}', tf, re.S).group(1)
    # multipart uploads have a non-MD5 ETag: an etag argument means a 650 MB upload every apply
    assert not re.search(r"^\s*etag\s*=", obj, re.M)
    assert "${local.router_hash}" in obj  # content-addressed key instead
    cfg = re.search(r'resource "aws_sagemaker_endpoint_configuration" "router" \{\s*(?:#[^\n]*\n\s*)*name\s*=\s*"([^"]+)"', tf).group(1)
    # create_before_destroy: the replacement needs a new name whenever memory changes
    assert "router_hash" in cfg and "serverless_memory_mb" in cfg


def test_lambda_code_imports_without_build_time_packages():
    """The Lambda zip ships only package.LAMBDA_DEPS (+ boto3 from the runtime). Regression:
    corpus.py imported lxml at module level, so the deployed function failed to start."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "for m in ('lxml', 'sklearn', 'torch', 'transformers', 'sentence_transformers'):\n"
        "    sys.modules[m] = None\n"
        "import aftercare.lambda_handler, aftercare.corpus, aftercare.retrieval, aftercare.aws\n"
        "import aftercare.llm, aftercare.assistant, aftercare.judge\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
