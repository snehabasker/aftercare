# Running aftercare on AWS (Bedrock + SageMaker + Lambda)

```
customer question
   │  Lambda function URL (IAM auth, SigV4)
   ▼
aftercare-assistant (Lambda, Python 3.12)
   ├─ aftercare-router (SageMaker serverless,     one call: question -> e5 query vector
   │   HF PyTorch container)                                     + intent (7 classes)
   │     troubleshooting / out_of_scope -> hand over, no LLM call
   ├─ retrieval over the bundled corpus           BM25 + e5 passage vectors (computed offline,
   │                                              shipped in the zip), customer's language
   └─ Qwen3-235B (Bedrock, bedrock-mantle)        answer + citations, strict JSON schema
   ▼
CloudWatch Logs: one JSON line per answer (variant, intent, outcome, tokens, latency; no text)
```

Everything is pay-per-request: nothing costs money while idle except the S3 object (~1 GB, the
e5 weights; a few cents a month).

## Why these models (what a free-plan account can use)

The demo account is on the AWS free plan, which pins it to **eu-north-1 (Stockholm)** and limits
Bedrock. What we measured there (December 2026):

| path | result |
|---|---|
| `bedrock-runtime` (InvokeModel / Converse, incl. Titan embeddings) | "Operation not allowed" |
| `bedrock-mantle` OpenAI-compatible chat completions | works (needs the `x-amz-content-sha256` header) |
| Claude via bedrock-mantle | 403 "not available for this account" |
| Qwen3-235B, Qwen3-32B, gpt-oss-120b/20b, DeepSeek V3.2, GLM-4.7-flash | work, ~3 s per answer |
| Mistral, Gemma, Nemotron | requests hang until timeout |

So embeddings run on SageMaker (the same multilingual-e5-base used offline, so the
benchmark's retrieval numbers carry over), generation uses Qwen3-235B, and the judge is
DeepSeek V3.2: a different family from every generator (Qwen, Ministral), so no judge grades its
own family. gpt-oss-120b was the first choice but ignores the strict schema (15 of 16 dev
judgements were empty or invalid JSON); DeepSeek V3.2 and Qwen3-32B returned 16/16.
On an account with full Bedrock access, `--llm bedrock:claude-opus-5-5` (Claude through
bedrock-mantle) and `--embedder titan` work too (`llm.py`, `aws.py`).

## One-time setup

1. **Credentials** - in your own terminal (never paste keys into a chat or a file in the repo):
   `aws configure --profile aftercare` (access key of an IAM user with admin rights on this
   demo account). Region: `eu-north-1`.
2. `cp .env.example .env` and set `AWS_PROFILE=aftercare`, `AWS_REGION=eu-north-1`.

## Build, deploy, test

```powershell
$env:AWS_PROFILE="aftercare"; $env:AWS_REGION="eu-north-1"
aftercare eval-retrieval --embedder e5 --split dev   # passage vectors (cached in data/emb)
aftercare train-router --embedder e5                 # models/router-multilingual-e5-base.json
aftercare package router                             # build/router.tar.gz (e5 weights + head + code)
aftercare package lambda                             # build/lambda.zip (Linux wheels + corpus + vectors)
terraform -chdir=deploy/aws init
terraform -chdir=deploy/aws apply -var aws_profile=aftercare -var budget_email=<you@example.com>
aftercare ask "Mon blender est tombé en panne après 14 mois, que faire ?" `
  --url (terraform -chdir=deploy/aws output -raw function_url)
```

The first request after a while is a SageMaker serverless cold start (loading ~1 GB of weights:
tens of seconds); later ones take a few seconds, mostly generation.

The benchmark on Bedrock (no Lambda needed; it calls bedrock-mantle directly):

```powershell
aftercare run   --name qwen3-235b-bedrock-mono --llm mantle:qwen.qwen3-235b-a22b-2507 --split all
aftercare grade --name qwen3-235b-bedrock-mono --judge mantle:deepseek.v3.2
aftercare grade --name qwen7b-mono --judge mantle:deepseek.v3.2   # judge the local runs too
```

Then **tear down**: `terraform -chdir=deploy/aws destroy -var aws_profile=aftercare`.

## Cost (estimate, check the Bedrock and SageMaker price pages for eu-north-1)

| item | volume | order of magnitude |
|---|---|---|
| Qwen3-235B answers | 355 answers x ~2.5k in / ~0.3k out | well under a dollar |
| DeepSeek V3.2 judge | ~250 graded answers per run x 4 runs | well under a dollar |
| SageMaker serverless (3 GB) + Lambda | a few hundred invocations | cents |
| S3 (e5 archive) | ~1 GB while deployed | cents |

The Terraform budget (`budget_limit_usd`, default 20) emails at 50/80/100 % of actual spend.

## A/B experiment

`AFTERCARE_AB=hybrid,dense` splits traffic by a hash of `session_id` (sticky per customer) between
hybrid and dense retrieval. Each answer logs its arm; compare arms in CloudWatch Logs Insights:

```
fields variant, handover, latency_ms, output_tokens
| filter event = "answer"
| stats count(*) as n, avg(latency_ms) as latency, sum(handover) / count(*) as handover_rate by variant
```

Offline, the same comparison with gold labels is `aftercare eval-retrieval` (recall@5 per arm).

## Open items

* `bedrock-mantle:CreateInference` is granted on `*`: narrow it to model ARNs once a live
  AccessDenied shows their exact format.
* The function URL is IAM-only on purpose: an unauthenticated URL could be used to spend Bedrock
  tokens. A public demo would need API Gateway with a usage plan and a WAF rate limit.
* New accounts are capped at 3072 MB per serverless endpoint (quota 'Memory size in MB per
  serverless endpoint'); the first apply with 4096 failed with ResourceLimitExceeded.

## Live check

Deployed and called on 2026-12-17 (French, German, Italian), then destroyed: see
[live-deploy.md](live-deploy.md). Two bugs only the live system showed are in
[how-this-was-built.md](how-this-was-built.md).
