# aftercare - working agreement for Claude

## Commands (Windows; venv at .venv)
- Test: `.\.venv\Scripts\python.exe -m pytest`   Lint: `.\.venv\Scripts\python.exe -m ruff check .`
- Corpus: `aftercare build-corpus` (EU Publications Office / Cellar; cached in data/raw)
- Retrieval: `aftercare eval-retrieval --embedder e5|titan --split dev|test`
- Router: `aftercare train-router --embedder ...`, `aftercare eval-router --router e5|titan|ollama:<m>`
- Benchmark: `aftercare run --name <run> --llm ollama:<m>|mantle:<m>|bedrock:<m>`, then
  `aftercare grade --name <run> --judge rules|ollama:<m>|mantle:<m>|bedrock:<m>`
- Human labels: `aftercare label --name <run>`; agreement: `aftercare calibrate --grades runs/<run>/grades-*.jsonl`
- AWS: docs/aws.md (Terraform in deploy/aws; `aftercare package router|lambda` first). The
  free-plan account is eu-north-1 only; Claude/Titan are blocked there, use `mantle:` models.
- Slow test (downloads e5): `pytest -m slow`; run it after touching deploy/sagemaker/inference.py.

## Rules
- Never tune on the test split. Prompt, threshold and retrieval choices are made on dev.
- Never edit eval/questions.jsonl (via eval/build_questions.py) to make a number go up. Gold facts
  state what the cited provision says; fix a question only when it is wrong, and say so in the commit.
- Changing a prompt or output schema means bumping that module's version constant
  (assistant.PROMPT_VERSION, judge.JUDGE_VERSION, router.ROUTER_PROMPT_VERSION).
- The LLM judge is advisory until `calibrate` shows its agreement with human labels for that
  language. Report per-language agreement, never only the pooled number.
- Failures are recorded as failures: a model error, refusal or invalid JSON is graded as wrong,
  and a judge failure is "ungraded", never a pass.
- Unit tests never hit the network (fakes, httpx.MockTransport, HashEmbedder).
- deploy/sagemaker/inference.py: stdlib only, Python 3.9 syntax (a test enforces it).
- The function URL stays `AWS_IAM`; no public endpoint that spends Bedrock tokens.
- No secrets in code or in .env.example; AWS credentials come from the CLI profile.
- Every bug fixed gets a regression test that fails without the fix.
- Commits: no Co-Authored-By Claude trailer.
