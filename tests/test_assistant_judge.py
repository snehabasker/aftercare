from __future__ import annotations

import pytest

from aftercare.assistant import ANSWER_SCHEMA, Answer, answer
from aftercare.calibrate import agreement, calibration_report, cohen_kappa
from aftercare.judge import detect_lang, grade, rule_grade
from aftercare.llm import FakeLLM
from aftercare.runs import run_answers, run_grades, summarize


def ok_llm(citations=("SGD:10(1)",), handover=False, text="Le vendeur est responsable pendant deux ans."):
    return FakeLLM(lambda s, u: {"handover": handover, "answer": text,
                                 "citations": list(citations)})


def test_answer_cites_only_shown_excerpts(retriever, q_answerable):
    llm = ok_llm(citations=["SGD:10(1)", "SGD:99(9)"])
    a = answer(q_answerable.q["fr"], "fr", "q1", llm, retriever, k=3)
    assert a.citations == ["SGD:10(1)"]  # invented id dropped
    system, user = llm.calls[0]
    assert "French" in system
    assert "[SGD:10(1)]" in user and "vendeur" in user  # excerpts in the corpus language


def test_cross_lingual_answer_shows_english_excerpts(retriever, q_answerable):
    llm = ok_llm()
    answer(q_answerable.q["de"], "de", "q1", llm, retriever, corpus_lang="en", k=1)
    system, user = llm.calls[0]
    assert "German" in system
    assert "seller" in user or "consumer" in user or "repairer" in user


def test_handover_intent_skips_retrieval_and_llm(retriever):
    llm = ok_llm()
    a = answer("How do I reset my speaker?", "en", "t1", llm, retriever, intent="troubleshooting")
    assert a.handover and a.model == "router" and llm.calls == []


def test_invalid_model_output_is_an_error_not_an_answer(retriever, q_answerable):
    a = answer(q_answerable.q["en"], "en", "q1", FakeLLM(lambda s, u: "not json"), retriever)
    assert a.error and a.answer == "" and not a.handover


def test_schema_is_closed():
    assert ANSWER_SCHEMA["additionalProperties"] is False
    assert set(ANSWER_SCHEMA["required"]) == {"handover", "answer", "citations"}


@pytest.mark.parametrize(("text", "lang"), [
    ("Le vendeur est responsable de tout défaut pendant deux ans.", "fr"),
    ("Der Verkäufer haftet für die Mängel, die innerhalb von zwei Jahren auftreten.", "de"),
    ("El vendedor es responsable de los defectos que aparezcan en dos años.", "es"),
    ("Il venditore è responsabile per i difetti che si manifestano entro due anni.", "it"),
    ("The seller is liable for any defect that appears within two years.", "en"),
    ("OK", None),
])
def test_detect_lang(text, lang):
    assert detect_lang(text) == lang


def _a(lang="fr", **kw):
    base = dict(qid="q1", lang=lang, intent_pred=None, handover=False,
                answer="Le vendeur est responsable pendant deux ans.", citations=["SGD:10(1)"])
    base.update(kw)
    return Answer(**base)


def test_rules(q_answerable, q_unanswerable):
    assert rule_grade(q_unanswerable, _a(handover=True)).passed is True
    assert rule_grade(q_unanswerable, _a()).rule == "handover_missed"
    assert rule_grade(q_answerable, _a(handover=True)).rule == "wrongly_handed_over"
    assert rule_grade(q_answerable, _a(error="refusal")).rule == "error"
    wrong = rule_grade(q_answerable, _a(answer="The seller is liable for the defect for two years."))
    assert wrong.rule == "wrong_language" and wrong.passed is False
    g = rule_grade(q_answerable, _a(citations=["SGD:10(1)", "CRD:9(1)"]))
    assert g.passed is None and g.citation_precision == 0.5


def test_judge_failure_is_ungraded_not_passed(q_answerable):
    g = grade(q_answerable, _a(), FakeLLM(lambda s, u: "garbage"))
    assert g.verdict is None and g.passed is None and g.judge_error
    g = grade(q_answerable, _a(), FakeLLM(lambda s, u: {"reason": "x", "verdict": "great"}))
    assert g.verdict is None and "bad verdict" in g.judge_error


def test_judge_sees_english_facts_and_foreign_answer(q_answerable):
    judge = FakeLLM(lambda s, u: {"reason": "conveys it", "verdict": "correct"})
    g = grade(q_answerable, _a(), judge)
    assert g.passed is True and g.verdict == "correct"
    _, user = judge.calls[0]
    assert "- Two years from delivery." in user and "Le vendeur" in user


def test_run_resume_grade_and_summary(tmp_path, retriever, q_answerable, q_unanswerable):
    qs = [q_answerable, q_unanswerable]

    class Router:
        def predict(self, texts):
            return [("defect_guarantee" if "blender" in t or "Mixer" in t or "batidora" in t
                     or "frullatore" in t else "troubleshooting", 0.9) for t in texts]

    llm = ok_llm(text="Le vendeur est responsable pendant deux ans.")
    run = tmp_path / "r"
    answers = run_answers(run, qs, llm, retriever, router=Router(), langs=["fr"])
    assert len(answers) == 2
    assert len(llm.calls) == 1  # the troubleshooting question was routed to handover
    run_answers(run, qs, llm, retriever, router=Router(), langs=["fr"])
    assert len(llm.calls) == 1  # resumed: nothing regenerated
    with pytest.raises(ValueError, match="different config"):
        run_answers(run, qs, llm, retriever, router=Router(), langs=["fr"], method="bm25")

    judge = FakeLLM(lambda s, u: {"reason": "r", "verdict": "partial"})
    grades = run_grades(run, qs, judge)
    s = summarize(qs, answers, grades)["fr"]
    assert s["handover_recall"] == 1.0
    assert s["answer_accuracy"] == 0.0 and s["partial_rate"] == 1.0
    assert s["citation_precision"] == 1.0


def test_kappa_and_agreement():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert cohen_kappa([], []) is None
    ag = agreement([("correct", "correct"), ("partial", "correct"), ("incorrect", "incorrect")])
    assert ag["judge_more_lenient"] == 1 and ag["judge_stricter"] == 0
    assert ag["exact_agreement"] == pytest.approx(2 / 3)


def test_calibration_report_pairs_labels_with_grades(tmp_path):
    import json

    run = tmp_path / "myrun"
    run.mkdir()
    labels = tmp_path / "labels.jsonl"
    labels.write_text("\n".join(json.dumps(r) for r in [
        {"run": "myrun", "qid": "q1", "lang": "en", "label": "correct"},
        {"run": "myrun", "qid": "q2", "lang": "fr", "label": "incorrect"},
        {"run": "other", "qid": "q1", "lang": "en", "label": "incorrect"},
    ]), encoding="utf-8")
    grades = run / "grades-j.jsonl"
    grades.write_text("\n".join(json.dumps(r) for r in [
        {"qid": "q1", "lang": "en", "verdict": "correct", "judge": "j"},
        {"qid": "q2", "lang": "fr", "verdict": "correct", "judge": "j", "reason": "lenient"},
        {"qid": "q3", "lang": "fr", "verdict": None, "judge": "j"},
    ]), encoding="utf-8")
    rep = calibration_report(labels, [grades])["myrun:j"]
    assert rep["by_lang"]["all"]["n"] == 2
    assert rep["by_lang"]["all"]["judge_more_lenient"] == 1
    assert rep["disagreements"][0]["qid"] == "q2"


def test_invariance_translates_judges_and_reports(tmp_path, q_answerable):
    import json

    from aftercare.invariance import invariance_report, run_invariance

    run = tmp_path / "run1"
    run.mkdir()
    (run / "answers.jsonl").write_text(json.dumps(
        {"qid": "q1", "lang": "en", "intent_pred": None, "handover": False,
         "answer": "The seller is liable for two years.", "citations": ["SGD:10(1)"]}),
        encoding="utf-8")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"run": "run1", "qid": "q1", "lang": "en", "label": "partial"}),
                      encoding="utf-8")
    translator = FakeLLM(lambda s, u: {"translation": f"[{s.split('into ')[1][:6]}] {u}"})

    def judge_fn(s, u):  # lenient only in German
        return {"reason": "r", "verdict": "correct" if "[German" in u else "partial"}

    judge = FakeLLM(judge_fn, name="j")
    jpath = run_invariance(run, [q_answerable], labels, translator, judge)
    rep = invariance_report(jpath)
    assert rep["en"]["agree_human_3way"] == 1.0
    assert rep["de"]["flip_to_correct"] == 1 and rep["de"]["consistency_with_en"] == 0.0
    assert rep["fr"]["consistency_with_en"] == 1.0
    n_calls = len(translator.calls)
    run_invariance(run, [q_answerable], labels, translator, judge)  # resume: nothing redone
    assert len(translator.calls) == n_calls == 4


def test_regrade_retries_transport_errors_but_keeps_model_failures(tmp_path, retriever, q_answerable):
    from aftercare.llm import LLMResult

    class Flaky:
        name = "flaky"

        def __init__(self, error):
            self.error, self.calls = error, 0

        def complete_json(self, system, user, schema, max_tokens=1024):
            self.calls += 1
            if self.error:
                return LLMResult(None, "", self.name, error=self.error)
            return LLMResult({"reason": "r", "verdict": "correct"}, "", self.name)

    run = tmp_path / "r"
    run_answers(run, [q_answerable], ok_llm(), retriever, langs=["fr"])
    g = run_grades(run, [q_answerable], Flaky("ConnectError: [Errno 11001] getaddrinfo failed"))
    assert all(x.verdict is None for x in g)
    g = run_grades(run, [q_answerable], Flaky(None))  # same judge name: transport errors retried
    assert len(g) == 1 and g[0].verdict == "correct"

    run2 = tmp_path / "r2"
    run_answers(run2, [q_answerable], ok_llm(), retriever, langs=["fr"])
    run_grades(run2, [q_answerable], Flaky("invalid JSON: Expecting value"))
    again = Flaky(None)
    g = run_grades(run2, [q_answerable], again)
    assert again.calls == 0 and g[0].verdict is None  # a model failure is a result, not retried
