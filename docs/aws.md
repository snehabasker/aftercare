# Running aftercare on AWS (Bedrock + SageMaker + Lambda)

```
customer question
   │  Lambda function URL (IAM auth, SigV4)
   ▼
aftercare-assistant (Lambda, Python 3.12)
   ├─ Titan Text Embeddings V2 (Bedrock)        question -> 1024-d vector
   ├─ aftercare-router (SageMaker serverless)    vector -> intent (7 classes)
   │     troubleshooting / out_of_scope -> hand over, no LLM call
   ├─ hybrid retrieval over the bundled corpus   BM25 + Titan vectors, in the customer's language
   └─ Claude (Bedrock, bedrock-mantle)           answer + citations, JSON schema
   ▼
CloudWatch Logs: one JSON line per answer (variant, intent, outcome, tokens, latency; no text)
```

Everything is pay-per-request: nothing costs money while idle except the S3 object (a few KB).

## One-time setup

1. **Credentials** - in your own terminal (never paste keys into a chat or a file in the repo):
   `aws configure --profile aftercare` (access key of an IAM user with admin rights on this
   demo account) or `aws login --profile aftercare`. Region: `eu-north-1` (Stockholm).
2. **Bedrock model access** - Bedrock console, region eu-north-1, *Model access*: enable
   *Titan Text Embeddings V2* and *Anthropic Claude Opus 5.5* (and Claude Opus 4.8, the
   refusal fallback). Anthropic models ask for a short use-case form the first time.
3. `cp .env.example .env` and set `AWS_PROFILE=aftercare`, `AWS_REGION=eu-north-1`.

## Build, deploy, test

```powershell
$env:AWS_PROFILE="aftercare"; $env:AWS_REGION="eu-north-1"
aftercare eval-retrieval --embedder titan --split dev   # embeds the corpus once (cached in data/emb)
aftercare train-router --embedder titan                  # models/router-titan-v2-1024.json
aftercare eval-router --router titan
aftercare package router                                 # build/router.tar.gz
aftercare package lambda                                 # build/lambda.zip (Linux wheels)
terraform -chdir=deploy/aws init
terraform -chdir=deploy/aws apply -var aws_profile=aftercare -var budget_email=<you@example.com>
aftercare ask "Mon blender est tombé en panne après 14 mois, que faire ?" `
  --url (terraform -chdir=deploy/aws output -raw function_url)
```

The benchmark against Claude on Bedrock (no Lambda needed; it calls Bedrock directly):

```powershell
aftercare run   --name opus55-mono --llm bedrock:claude-opus-5-5 --split all
aftercare grade --name opus55-mono --judge bedrock:claude-opus-5-5
aftercare grade --name qwen7b-mono --judge bedrock:claude-opus-5-5   # judge the local runs too
```

Then **tear down**: `terraform -chdir=deploy/aws destroy -var aws_profile=aftercare`.

## Cost (estimate, check the Bedrock price page for eu-north-1)

| item | volume | order of magnitude |
|---|---|---|
| Titan V2 embeddings | 1,075 passages + ~500 queries, ~0.5M tokens | cents |
| Claude Opus 5.5 answers, effort low | 355 answers x ~2.5k in / ~0.5k out (thinking included) | a few dollars |
| Claude Opus 5.5 judge | ~250 graded answers per run x 3 runs | a few dollars |
| SageMaker serverless + Lambda | a few hundred invocations | cents |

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
