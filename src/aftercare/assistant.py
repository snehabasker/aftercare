"""The post-purchase assistant: route -> retrieve -> answer with citations, or hand over.

Changing SYSTEM, the user template or ANSWER_SCHEMA means bumping PROMPT_VERSION (results
record it, so runs with different prompts are never mixed in one table).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .llm import LLM
from .retrieval import Retriever

PROMPT_VERSION = "assistant-v1"

LANG_NAME = {"en": "English", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian"}

# Intents the assistant answers from law; the others are handed over without retrieval.
ANSWERED_INTENTS = ("defect_guarantee", "return_withdrawal", "commercial_guarantee",
                    "repair_after_guarantee", "delivery_payment")
HANDOVER_INTENTS = ("troubleshooting", "out_of_scope")
INTENTS = ANSWERED_INTENTS + HANDOVER_INTENTS

SYSTEM = """You are the after-sales assistant of an online marketplace in the EU. Customers ask \
about faulty products, returns, warranties, repairs and deliveries.

Rules:
- Answer ONLY from the EU law excerpts provided. Do not use outside knowledge.
- Write the answer in {language}, the customer's language, even if the excerpts are in another \
language.
- Be short and concrete (2-5 sentences). State the rule, the time limit or the cost that \
answers the question.
- Cite the ids of the excerpts you used in "citations" (for example "SGD:10(1)").
- National law can add to these EU rules; say so only if the excerpt itself says Member States \
may change the rule.
- If the excerpts do not answer the question (for example product troubleshooting, account \
or shopping questions), set "handover" to true, leave "citations" empty, and in "answer" tell \
the customer briefly that you will pass them to the right team.
"""

USER = """Customer question:
{question}

EU law excerpts:
{excerpts}"""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "handover": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["handover", "answer", "citations"],
    "additionalProperties": False,
}

HANDOVER_TEXT = {
    "en": "I can't help with that here, so I'm passing you to the right team.",
    "fr": "Je ne peux pas vous aider sur ce point ici, je vous transfère à l'équipe compétente.",
    "de": "Dabei kann ich hier nicht helfen, ich leite Sie an das zuständige Team weiter.",
    "es": "No puedo ayudarle con esto aquí, le paso con el equipo adecuado.",
    "it": "Non posso aiutarla su questo qui, la passo al team competente.",
}


@dataclass
class Answer:
    qid: str
    lang: str
    intent_pred: str | None
    handover: bool
    answer: str
    citations: list[str]
    retrieved: list[str] = field(default_factory=list)
    model: str = ""
    prompt_version: str = PROMPT_VERSION
    error: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def format_excerpts(retriever: Retriever, ids: list[str], lang: str) -> str:
    parts = []
    for cid in ids:
        c = retriever.chunk(cid, lang)
        parts.append(f"[{cid}] {c.title}\n{c.text}")
    return "\n\n".join(parts)


def answer(question: str, lang: str, qid: str, llm: LLM, retriever: Retriever, *,
           intent: str | None = None, corpus_lang: str | None = None, method: str = "hybrid",
           k: int = 5, query_vec=None) -> Answer:
    """Answer one question. A routed handover intent skips retrieval and the LLM entirely."""
    if intent in HANDOVER_INTENTS:
        return Answer(qid, lang, intent, True, HANDOVER_TEXT[lang], [], model="router")
    corpus_lang = corpus_lang or lang
    hits = retriever.search(question, lang, corpus_lang, method, k=k, query_vec=query_vec)
    ids = [h.id for h in hits]
    res = llm.complete_json(
        SYSTEM.format(language=LANG_NAME[lang]),
        USER.format(question=question, excerpts=format_excerpts(retriever, ids, corpus_lang)),
        ANSWER_SCHEMA,
    )
    out = Answer(qid, lang, intent, False, "", [], ids, llm.name, error=res.error,
                 input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                 latency_s=res.latency_s)
    if res.data is None:
        return out  # a failure is recorded as a failure, and graded as wrong
    out.handover = bool(res.data.get("handover"))
    out.answer = str(res.data.get("answer", ""))
    # keep only citations that point at excerpts we actually showed the model
    out.citations = [c for c in res.data.get("citations", []) if c in ids]
    return out
