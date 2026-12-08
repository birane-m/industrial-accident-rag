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


def test_reponse_sans_partie():
    assert split_claims("Aucun accident ne correspond.") == []


def test_lignes_sans_puce():
    text = "**Accidents similaires** :\nFuite sur une purge [ARIA 1].\nRenversement [ARIA 2]."
    assert [c["affirmation"] for c in split_claims(text)] == [
        "Fuite sur une purge [ARIA 1].",
        "Renversement [ARIA 2].",
    ]


def test_paragraphe_apres_le_titre():
    text = "**Accidents similaires** : Incendie [ARIA 6803]. Feu dans un dépôt [ARIA 22166]."
    claims = split_claims(text)
    assert [c["citations"] for c in claims] == ["6803", "22166"]


def test_liste_separee_par_points_virgules():
    text = (
        "**Causes récurrentes** : Rallonges défectueuses [ARIA 1] ; stockage mal encadré [ARIA 2]."
    )
    assert [c["citations"] for c in split_claims(text)] == ["1", "2"]


def test_review_markdown():
    record = {"id": "q001", "question": "dépotage", "text": ANSWER}
    accident = {"numero_aria": 32660, "titre": "Fuite", "date": "18/12/2006", "contenu": "Récit."}
    text = review_markdown(record, [accident])
    assert text.startswith("## q001 : dépotage")
    assert "[ARIA 32660] Fuite (18/12/2006)" in text


def test_cited_sources_text():
    from accident_rag.evaluation.faithfulness import cited_sources_text

    accidents = {1: {"numero_aria": 1, "titre": "Fuite", "date": "01/01/2000", "contenu": "Récit."}}
    text = cited_sources_text("1 99", accidents)
    assert text.startswith("[ARIA 1] Fuite (01/01/2000)")
    assert "[ARIA 99] absent des accidents fournis" in text
    assert cited_sources_text("", accidents) == "(aucune citation)"
