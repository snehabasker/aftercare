# Live deployment check (2026-12-17)

Deployed with `terraform -chdir=deploy/aws apply` to eu-north-1, called through the IAM-authenticated
Lambda function URL with `aftercare ask`, then destroyed. Responses as returned; the function URL and
account id are omitted.

## French: blender broke after 14 months, shop says 1-year warranty (cold start (SageMaker serverless + Lambda))

```json
{
  "status": 200,
  "intent": "defect_guarantee",
  "intent_probability": 0.38105319168562574,
  "handover": false,
  "answer": "En vertu de la loi de l'UE, le vendeur est responsable pendant au moins deux ans après l'achat. Si une réparation est effectuée dans ce délai, la responsabilité est prolongée d'un an supplémentaire. Vous avez donc le droit de demander une réparation ou un remplacement sans frais. Le magasin ne peut pas refuser sous prétexte que sa garantie commerciale est d'un an.",
  "citations": [
    "R2R:16"
  ],
  "variant": "hybrid",
  "lang": "fr",
  "model": "mantle/qwen.qwen3-235b-a22b-2507",
  "latency_ms": 23037
}
```

## German: bought a laptop 5 days ago, can I return it? (warm)

```json
{
  "status": 200,
  "intent": "return_withdrawal",
  "intent_probability": 0.3073655941776216,
  "handover": false,
  "answer": "Ja, Sie können den Laptop innerhalb von 14 Tagen nach Erhalt ohne Angabe von Gründen zurückgeben. Sie müssen die Waren spätestens 14 Tage nach Widerruf absenden. Die Rücksendekosten tragen Sie, es sei denn, der Händler hat etwas anderes vereinbart. Der Händler muss Ihnen danach den Kaufpreis unverzüglich erstatten.",
  "citations": [
    "CRD:14(1)",
    "CRD:18(3)"
  ],
  "variant": "dense",
  "lang": "de",
  "model": "mantle/qwen.qwen3-235b-a22b-2507",
  "latency_ms": 1521
}
```

## Italian: how do I pair my headphones over Bluetooth? (handover: no LLM call)

```json
{
  "status": 200,
  "intent": "troubleshooting",
  "intent_probability": 0.6191450454698626,
  "handover": true,
  "answer": "Non posso aiutarla su questo qui, la passo al team competente.",
  "citations": [],
  "variant": "dense",
  "lang": "it",
  "model": "router",
  "latency_ms": 159
}
```

## CloudWatch: one line per answer, no customer text

```
{"event": "answer", "variant": "hybrid", "lang": "fr", "intent": "defect_guarantee", "intent_probability": 0.381, "handover": false, "n_citations": 1, "error": null, "input_tokens": 1985, "output_tokens": 126, "latency_ms": 23037}
{"event": "answer", "variant": "dense", "lang": "de", "intent": "return_withdrawal", "intent_probability": 0.307, "handover": false, "n_citations": 2, "error": null, "input_tokens": 1238, "output_tokens": 126, "latency_ms": 1521}
{"event": "answer", "variant": "dense", "lang": "it", "intent": "troubleshooting", "intent_probability": 0.619, "handover": true, "n_citations": 0, "error": null, "input_tokens": 0, "output_tokens": 0, "latency_ms": 159}
```

Notes: the French answer is right on the law but cites the Right to Repair Directive's amendment
(R2R:16) rather than the Sale of Goods Directive's article 10(1), which the offline benchmark marks as
gold. Router confidences on these messages are low (0.31-0.62); the decision is still right because
the answer/handover boundary is what matters (0.96-0.99 offline).
