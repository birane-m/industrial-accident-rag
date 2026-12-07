"""Tests du découpage des réponses en affirmations et du document de relecture."""

from accident_rag.evaluation.faithfulness import review_markdown, split_claims

ANSWER = """**Accidents similaires** :
- Fuite sur une purge de conduite [ARIA 32660].
- Renversement d'un camion-citerne [ARIA 10809].

**Causes récurrentes** : Interventions humaines [ARIA 10809, ARIA 15581].

**Enseignements tirés des récits** :
1. Remplacer les vis de purge par des jauges magnétiques [ARIA 26977].

**Pistes complémentaires** :
- Former les conducteurs aux manœuvres en site.
"""


def test_une_affirmation_par_puce():
    claims = split_claims(ANSWER)
    assert len(claims) == 5
    assert claims[0]["partie"] == "Accidents similaires"
    assert claims[0]["affirmation"] == "Fuite sur une purge de conduite [ARIA 32660]."


def test_texte_sur_la_ligne_du_titre():
    claims = split_claims(ANSWER)
    assert claims[2]["partie"] == "Causes récurrentes"
    assert claims[2]["citations"] == "10809 15581"


def test_liste_numerotee():
    assert split_claims(ANSWER)[3]["affirmation"].startswith("Remplacer les vis de purge")


def test_pistes_marquees_comme_suggestions():
    claims = split_claims(ANSWER)
    assert claims[-1]["suggestion"] is True
    assert not any(c["suggestion"] for c in claims[:-1])
    assert claims[-1]["citations"] == ""


def test_reponse_sans_puce():
    assert split_claims("Aucun accident ne correspond.") == []


def test_review_markdown():
    record = {"id": "q001", "question": "dépotage", "text": ANSWER}
    accident = {"numero_aria": 32660, "titre": "Fuite", "date": "18/12/2006", "contenu": "Récit."}
    text = review_markdown(record, [accident])
    assert text.startswith("## q001 : dépotage")
    assert "[ARIA 32660] Fuite (18/12/2006)" in text
