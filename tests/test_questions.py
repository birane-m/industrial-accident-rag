"""Tests de la construction des questions de test (avec un faux modèle de langage)."""

from types import SimpleNamespace

import pandas as pd
import pytest

from accident_rag.evaluation.questions import (
    clean_question,
    generate_question,
    select_sources,
    word_overlap,
)

LONG = " ".join(["mot"] * 40)


@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "numero_aria": [1, 2, 3, 4, 5],
            "contenu": [LONG, LONG, "récit trop court", LONG, LONG],
            "causes_premieres": [["Rupture"], ["Erreur"], ["Rupture"], [], ["Rupture"]],
            "equipements": [["Vanne"], ["Pompe"], ["Vanne"], ["Vanne"], ["Vanne"]],
            "type_evenement": [["Rejet"], ["Incendie"], ["Rejet"], ["Rejet"], ["Rejet"]],
        }
    )


def test_select_sources_filtre(df):
    # 3 : récit trop court ; 4 : causes non renseignées
    assert select_sources(df, n=3, seed=0) == [1, 2, 5]


def test_select_sources_reproductible(df):
    assert select_sources(df, n=2, seed=7) == select_sources(df, n=2, seed=7)


def test_clean_question():
    assert clean_question("  « Description : dépotage\n d'ammoniac »  ") == "dépotage d'ammoniac"


class FakeChatClient:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=self.answer))


def test_generate_question():
    client = FakeChatClient('"Transfert d\'ammoniac depuis un camion-citerne vers un stockage."')
    question = generate_question(client, "qwen3:4b-instruct", "Une fuite survient lors du...")
    assert question == "Transfert d'ammoniac depuis un camion-citerne vers un stockage."
    call = client.calls[0]
    assert call["think"] is False
    assert "Une fuite survient lors du..." in call["messages"][1]["content"]


def test_word_overlap():
    pytest.importorskip("Stemmer")
    assert word_overlap("fuite d'ammoniac", "Une fuite d'ammoniac se produit.") == 1.0
    assert word_overlap("incendie entrepôt", "Une fuite d'ammoniac se produit.") == 0.0
    assert word_overlap("", "récit") == 0.0
