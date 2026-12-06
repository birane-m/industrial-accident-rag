"""Tests de la pertinence calculée à partir des labels, et de l'évaluation d'une méthode."""

import pandas as pd
import pytest

from accident_rag.evaluation.relevance import LabelRelevance, jaccard
from accident_rag.evaluation.runner import evaluate_question, evaluate_retriever, random_baseline
from accident_rag.retrieval.base import Hit


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "numero_aria": [1, 2, 3, 4],
            "causes_premieres": [["Rupture"], ["Rupture"], ["Erreur"], ["Rupture"]],
            "equipements": [["Vanne"], ["Vanne"], ["Réservoir"], []],  # 4 : non jugeable
            "type_evenement": [["Incendie"], ["Incendie", "Explosion"], ["Rejet"], ["Rejet"]],
        }
    )


def test_jaccard():
    assert jaccard(frozenset("ab"), frozenset("ab")) == 1.0
    assert jaccard(frozenset("ab"), frozenset("bc")) == pytest.approx(1 / 3)
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_accidents_jugeables(df):
    relevance = LabelRelevance(df)
    assert relevance.is_judged(1) and not relevance.is_judged(4)


def test_gain(df):
    relevance = LabelRelevance(df)
    # Causes et équipements identiques (1 et 1), types : {Incendie} contre {Incendie, Explosion}
    assert relevance.gain(1, 2) == pytest.approx((1 + 1 + 0.5) / 3)
    assert relevance.gain(1, 3) == 0.0


def test_gains_ideaux(df):
    relevance = LabelRelevance(df)
    assert relevance.ideal_gains(1, k=10) == pytest.approx([2.5 / 3, 0.0])


def test_evaluate_question(df):
    relevance = LabelRelevance(df)
    # Classement : 4 (non jugeable), 1 (l'origine, en 2e position), 3, 2
    measures = evaluate_question([4, 1, 3, 2], source=1, relevance=relevance, k=10)
    assert measures["rang_reciproque"] == 0.5
    assert measures["rappel@1"] == 0.0 and measures["rappel@5"] == 1.0
    # Liste condensée : [3, 2] (sans l'origine ni l'accident non jugeable), gains [0, 0.833]
    assert measures["recouvrement@10"] == pytest.approx(2.5 / 6)
    assert 0 < measures["ndcg@10"] < 1


class FixedRetriever:
    """Fausse méthode de recherche qui renvoie toujours le même classement."""

    def search(self, query, k=10):
        return [Hit(i, 1.0 / rank) for rank, i in enumerate([2, 1, 3], start=1)][:k]


def test_evaluate_retriever(df):
    questions = pd.DataFrame({"id": ["q1"], "source": [1], "question": ["une vanne fuit"]})
    results = evaluate_retriever(FixedRetriever(), questions, LabelRelevance(df))
    assert results.loc[0, "rang_reciproque"] == 0.5
    assert results.loc[0, "ndcg@10"] == pytest.approx(1.0)  # 2 puis 3 : ordre idéal


def test_random_baseline(df):
    questions = pd.DataFrame({"source": [1]})
    assert random_baseline(questions, LabelRelevance(df)) == pytest.approx((2.5 / 3 + 0) / 2)
