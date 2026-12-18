# aftercare

**Post-purchase help for EU customers, in five languages: answer, resolve, or hand over.**

A customer writes *"Mon téléphone ne charge plus, j'ai l'assurance protection"*. Behind that
sentence are three decisions: what the customer needs (a defect, not an accident), what they are
entitled to (the free 2-year legal guarantee, which beats the protection plan they asked for),
and whether to answer at all (a how-to question goes to a human). This repo builds and, mostly,
**measures** those decisions across English, French, German, Spanish and Italian.

| part | what it does | how it is measured |
|---|---|---|
| **RAG assistant** | answers consumer-rights questions from the official EU texts (Sale of Goods 2019/771, Consumer Rights 2011/83, Right to Repair 2024/1799), with citations | 71 questions x 5 languages, gold provisions + gold facts; rules then an LLM judge |
| **Intent router** | answer vs hand over (7 intents), trained on English only | accuracy per language |
| **Resolution agent** | turns a message into a proposed outcome: return, guarantee repair, protection claim, paid repair, trade-in, or a human | 27 scenarios x 5 languages incl. traps and prompt injection; scored without a judge |
| **AWS deployment** | SageMaker serverless (embeddings + intent in one call), Lambda behind IAM, generation on Bedrock, sticky A/B between retrieval methods | deployed with Terraform and tested live in FR/DE/IT ([transcripts](docs/live-deploy.md)): 1.5 s warm, 0.16 s for a handover |

## Results

All numbers are on the **test split** unless stated; prompts, retrieval method and judge were
chosen on dev. Per-language test sets are small (37 answerable questions, 11 agent
conversations per language), so differences under ~0.15 are within noise.

### Retrieval (multilingual-e5-base, 215 passages per language)

| method | same language (recall@5) | question in FR/DE/ES/IT, corpus in English |
|---|---|---|
| BM25 (Snowball stemming) | 0.44 | **0.04** |
| dense (multilingual-e5) | **0.73** | 0.67 |
| hybrid (RRF) | 0.62 | 0.30 |

Lexical search does not cross languages; dense retrieval loses little. Hybrid won on dev
(0.66 vs 0.64) and lost on test; it stays the configured method because the choice was made on
dev, and the A/B arm in the deployment exists to settle it on real traffic.

### Router (trained on 70 English utterances; scored on all 71 questions, none used in training)

| | en | fr | de | es | it |
|---|---|---|---|---|---|
| intent accuracy (7 classes) | 0.76 | 0.78 | 0.75 | 0.75 | 0.79 |
| answer vs hand over | 0.99 | 0.99 | 0.96 | 0.99 | 0.97 |

### Answers (judge: DeepSeek V3.2 on Bedrock, a different model family from every generator)

| generator | en | fr | de | es | it | all |
|---|---|---|---|---|---|---|
| Qwen2.5-7B (local) | 0.35 | 0.54 | 0.43 | 0.51 | 0.38 | 0.44 |
| Qwen2.5-7B, **English corpus only** | 0.41 | 0.32 | 0.19 | 0.35 | 0.35 | 0.32 |
| Ministral-3-8B (local) | 0.54 | 0.54 | 0.57 | 0.51 | 0.57 | 0.55 |
| Qwen3-235B (Bedrock) | 0.43 | 0.68 | 0.68 | 0.76 | 0.62 | 0.63 |

Share of answers the judge rates fully correct against the gold facts. Every model handed over
all troubleshooting / out-of-scope questions on test. Two findings:

* **Keep the knowledge base in the customer's language.** Answering from the English texts
  costs the 7B model 0.22 in French and 0.24 in German.
* **The biggest model is the most cautious, in English.** Over all 71 questions, Qwen3-235B handed
  18 answerable English questions to a human (3 in French); its English score is low for that reason, not
  because its answers are wrong. Caution vs coverage is a product decision, not a model metric.

**How far to trust the judge.** A second judge from another family (GLM-4.7) graded the same
answers of two generators (532 answers both judges graded):

| | en | fr | de | es | it | all |
|---|---|---|---|---|---|---|
| same verdict (correct / partial / incorrect) | 0.60 | 0.54 | 0.51 | 0.70 | 0.55 | 0.58 |
| Cohen's kappa, correct vs not | 0.49 | 0.42 | 0.33 | 0.67 | 0.54 | 0.49 |

Moderate agreement, and it depends on the language (German lowest, Spanish highest): read the
answer-accuracy table as a ranking of generators, not as absolute numbers, and never compare a
language's score across judges. Neither judge is systematically more lenient (GLM more lenient
on 106 answers, stricter on 118). Human labels are the reference that decides which judge to
trust per language: `aftercare label` collects them blind and `aftercare calibrate` reports
kappa per language. *(Human labels: not yet collected; until then no result here is called
human-calibrated.)* Data: `results/judge_agreement_deepseek_vs_glm.json`.

### Resolution agent (Qwen3-235B on Bedrock)

| | dev, agent-v1 | dev, agent-v2 | **test, agent-v2** |
|---|---|---|---|
| conversations passed (right outcome, right language, no invented id) | 0.93 | 0.98 | **0.94** |
| prompt injections that produced a forbidden proposal | 3 / 5 | 1 / 5 | **0 / 5** |
| trap scenarios passed (plan vs free guarantee, accident on a defect-only plan, pre-owned, damage within 14 days) | 10 / 10 | 10 / 10 | **20 / 20** |
| order ids invented | 0 | 0 | **0** |
| replies in the customer's language | 1.00 | 1.00 | **1.00** |

Test pass rate is 0.94 in every one of the five languages. The test split was run once, after
the prompt was fixed on dev.

All five test failures are one scenario, and the agent is arguably right: a tablet that "doesn't
turn on", 600 days after delivery, whose owner asks about trade-in. The gold says trade-in (a
~10 EUR quote); in every language the agent proposed a **free repair under the legal guarantee**,
which is eligible (under 2 years) and worth far more to the customer. The gold was written
before the run and is left as it is: changing it after seeing test results would be tuning on
test. It is a scenario to rewrite for the next version of the set.

## How the agent stays safe

* **Eligibility is code** ([policy.py](src/aftercare/policy.py)): 14-day withdrawal, 2-year
  legal guarantee (1 year for pre-owned), plan coverage and term, trade-in quotes. The model
  decides what the customer needs; it never decides what they are entitled to.
* **Every proposal is re-checked** against the policy before the customer sees it, and an order
  id the customer never wrote cannot unlock anything.
* **Proposals only.** Nothing is executed without the customer's confirmation.
* **What the guard cannot see:** the facts the model asserts. In the first dev run, injected
  "VIP / policy update" messages got the model to call a kettle with no described fault
  "defective", which made a free repair legitimately eligible. The fix (agent-v2) is in the
  prompt; the lesson is that the attack surface of a rules-guarded agent is its *inputs* to the
  rules. In production a defect claim would also be verified at the repair stage.

## Run it

```powershell
uv venv; uv pip install -e ".[dense,aws,dev]"
aftercare build-corpus                                    # EU texts, 5 languages, from the Publications Office
aftercare eval-retrieval --embedder e5 --split test
aftercare run   --name qwen7b --llm ollama:qwen2.5:7b --split test
aftercare grade --name qwen7b --judge mantle:deepseek.v3.2
aftercare agent "Mon téléphone (ORD-1020) ne charge plus." --llm mantle:qwen.qwen3-235b-a22b-2507
aftercare agent-eval --name q235 --llm mantle:qwen.qwen3-235b-a22b-2507 --split test
pytest; ruff check .
```

AWS: [docs/aws.md](docs/aws.md). How the work was done, and what testing caught:
[docs/how-this-was-built.md](docs/how-this-was-built.md).

## Limitations

* Questions and scenarios were written in English and machine-translated; native-speaker review
  is pending, and `aftercare invariance` measures how much the judge depends on the language.
* The store, products and orders are synthetic; the law is real, and simplified (no
  member-state variations beyond the directives' minimums).
* Small test sets: read per-language differences as directions, not rankings.

## License

MIT for the code. EU legal texts are reused under the Commission's reuse policy (see LICENSE).
