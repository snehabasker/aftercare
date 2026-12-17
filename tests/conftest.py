from __future__ import annotations

import pytest

from aftercare.corpus import LANGS, Chunk
from aftercare.evaluate import Question
from aftercare.retrieval import HashEmbedder, Retriever

TEXTS = {
    "SGD:10(1)": {
        "en": "The seller shall be liable for any lack of conformity which becomes apparent within two years of delivery.",
        "fr": "Le vendeur répond de tout défaut de conformité qui apparaît dans un délai de deux ans à compter de la livraison.",
        "de": "Der Verkäufer haftet für jede Vertragswidrigkeit, die innerhalb von zwei Jahren nach der Lieferung offenbar wird.",
        "es": "El vendedor será responsable de cualquier falta de conformidad que se manifieste en un plazo de dos años desde la entrega.",
        "it": "Il venditore è responsabile di qualsiasi difetto di conformità che si manifesti entro due anni dalla consegna.",
    },
    "CRD:9(1)": {
        "en": "The consumer shall have a period of 14 days to withdraw from a distance contract without giving any reason.",
        "fr": "Le consommateur dispose d'un délai de 14 jours pour se rétracter d'un contrat à distance sans motiver sa décision.",
        "de": "Der Verbraucher hat eine Frist von 14 Tagen, um einen Fernabsatzvertrag ohne Angabe von Gründen zu widerrufen.",
        "es": "El consumidor dispondrá de un plazo de 14 días para desistir de un contrato a distancia sin indicar el motivo.",
        "it": "Il consumatore dispone di un periodo di 14 giorni per recedere da un contratto a distanza senza dover fornire motivazioni.",
    },
    "R2R:5(8)": {
        "en": "Consumers may seek repair from any repairer of their choice.",
        "fr": "Les consommateurs peuvent faire réparer leurs biens par le réparateur de leur choix.",
        "de": "Verbraucher können die Reparatur bei einem Reparateur ihrer Wahl in Anspruch nehmen.",
        "es": "Los consumidores podrán solicitar la reparación a cualquier reparador de su elección.",
        "it": "I consumatori possono rivolgersi a qualsiasi riparatore di loro scelta.",
    },
}


@pytest.fixture
def chunks() -> list[Chunk]:
    out = []
    for cid, by_lang in TEXTS.items():
        doc, rest = cid.split(":")
        art, para = rest.split("(")
        for lang in LANGS:
            out.append(Chunk(cid, lang, doc, art, int(para.rstrip(")")), f"Article {art}",
                             by_lang[lang]))
    return out


@pytest.fixture
def retriever(chunks) -> Retriever:
    return Retriever(chunks, HashEmbedder())


def make_q(qid="q1", gold=("SGD:10(1)",), facts=("Two years from delivery.",), intent="defect_guarantee",
           text=None) -> Question:
    text = text or {lg: f"question {qid} in {lg}" for lg in LANGS}
    return Question(qid, intent, bool(gold), tuple(gold), tuple(facts), "test", text)


@pytest.fixture
def q_answerable() -> Question:
    return make_q(text={
        "en": "My blender broke after 14 months, is the seller still liable?",
        "fr": "Mon blender est tombé en panne après 14 mois, le vendeur est-il responsable ?",
        "de": "Mein Mixer ist nach 14 Monaten kaputt, haftet der Verkäufer noch?",
        "es": "Mi batidora se rompió a los 14 meses, ¿sigue siendo responsable el vendedor?",
        "it": "Il mio frullatore si è rotto dopo 14 mesi, il venditore è ancora responsabile?",
    })


@pytest.fixture
def q_unanswerable() -> Question:
    return make_q("q2", gold=(), facts=(), intent="troubleshooting")
