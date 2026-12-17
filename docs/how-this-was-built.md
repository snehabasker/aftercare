# How this was built

This project was built with an AI coding agent (Claude Code) doing most of the typing: code,
tests, Terraform, and the first drafts of the benchmark questions and agent scenarios. That is
how I work day to day, so this page says plainly how the work was split and what kept the
output honest. Everything here can be checked against the commit history and the tests.

## The split

**Delegated to the agent:** implementation, test scaffolding, refactors, the Terraform, first
drafts of questions and translations, running experiments.

**Not delegated:** what the system is for and what "correct" means (gold facts that state what
the cited provision says, the policy rules, which outcome is best for the customer), which
numbers count (dev/test discipline, metrics per language, never only pooled), the human labels
that calibrate the judge, and reading the failures before believing a number.

**The working agreement** the agent follows is committed as [`CLAUDE.md`](../CLAUDE.md): never
tune on the test split, never edit gold to move a number, bump a prompt's version when it
changes, treat the LLM judge as advisory until calibrated per language. It is in the repo on
purpose: the rules that govern how code gets written belong with the code.

## Guardrails that are tests, not intentions

| guardrail | enforced by |
|---|---|
| A prompt cannot change without a version bump, so every result traces to its exact prompt | `eval/prompts.lock.json` + `test_every_prompt_change_bumps_its_version` |
| Agent gold cannot drift from the policy | `test_gold_matches_the_policy_top_option` |
| A judge failure is "ungraded", never a pass | `test_judge_failure_is_ungraded_not_passed` |
| A model cannot hand out an outcome the policy forbids | `policy.check_proposal` on every proposal; `test_policy_blocks_a_proposal...` |
| An order id the customer never wrote cannot unlock anything | `test_an_invented_order_id_is_flagged...` |
| The endpoint's embeddings equal the offline ones | `test_sagemaker_inference_embeddings_match_sentence_transformers` (slow) |
| No customer text in production logs | `test_lambda_handler` |
| Every code bug fixed has a regression test that fails without the fix | see below |

## What testing and measurement caught

Generated code that runs is not code that is right. Each of these is a commit:

| symptom | cause | fix |
|---|---|---|
| (found in review, before it bit) | Ollama's default context (4,096 tokens) silently truncates long prompts instead of failing | set `num_ctx`, and make a full context an error (`test_ollama_full_context_is_an_error...`) |
| Router predicted one class for every input | scikit-learn stores one coefficient row for binary problems; the softmax then always picks class 0 | expand to two rows (regression test) |
| Bedrock calls hung until timeout | the Mantle endpoint needs the `x-amz-content-sha256` header | `6211e3f`, test checks the header matches the body |
| 232 of 355 answers "ungraded" | gpt-oss-120b ignored the strict JSON schema (15 of 16 dev judgements invalid) | judge switched to DeepSeek V3.2 after a 16-answer dev comparison (`39af7e5`) |
| Italian accuracy 0.19 instead of 0.64 | 37 DNS failures on my network were scored as wrong answers | transport errors are retried, model errors are kept (`b97208e`) |
| Deploy failed at the last step | new accounts are capped at 3 GB per serverless endpoint | `735f35d` |
| Every `terraform apply` re-uploaded 650 MB | a multipart upload's S3 ETag is not the file's MD5, so `etag = filemd5(...)` always differs | content-addressed key instead (`test_terraform_does_not_reupload_or_collide`) |
| Lambda failed to start on the first live call | `corpus.py` imported lxml (build-time only) at module level; unit tests had every package installed | lazy import; test imports the Lambda modules with build-time packages blocked |
| Endpoint returned `["{...}", "application/json"]` | the Hugging Face container sends `output_fn`'s return value as the body; the `(body, type)` tuple is the scikit-learn container's convention, and the unit test had asserted that | return the body only; test asserts the body parses to the object |
| Agent dev run: prompt injection worked in 3/5 languages | the policy guard held, but the model relabelled a product with no described fault as "defect", which made a free repair eligible | agent-v2: the issue comes only from what the customer describes; test split run once afterwards (0/5) |
| Hybrid retrieval won on dev (0.66 vs 0.64 recall@5) and lost on test (0.62 vs 0.73) | small dev set | kept the dev choice and reported both; moving the method after seeing test would be tuning on test |

## Provenance

* Legal texts: official EU translations (EUR-Lex / Publications Office), not machine-translated.
* Benchmark questions and agent scenarios: drafted in English with the agent, each tied to the
  provision ids it is about (and, for the agent, pinned to the policy by a test); FR/DE/ES/IT
  versions are LLM translations, not yet reviewed by native speakers. This is a limitation, and
  the translation-invariance test (`aftercare invariance`) exists because of it.
* Orders, products and the store are synthetic.

## What I would do differently

* **Ship code separately from weights.** Model code and the 650 MB of weights share one
  archive, so a one-line fix to `output_fn` meant another 19-minute upload. The fix is a
  container that reads code from its own small artifact.
* **Run a container contract test before deploying**, not just unit tests of the handler
  functions. Two of the live bugs were about the container's conventions, not my logic.
