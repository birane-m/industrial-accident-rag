"""Tests de l'API web, avec un vrai pipeline branché sur une fausse recherche et un faux modèle.

Aucun index ni Ollama n'est nécessaire : create_app reçoit le pipeline de test à la place du vrai.
"""

import json
import logging

import pandas as pd
import pytest

# Le client de test a besoin de FastAPI et de httpx2 (dépendance de développement).
pytest.importorskip("fastapi.testclient")

from fastapi.testclient import TestClient  # noqa: E402

from accident_rag.api.main import HideHealthChecks, create_app  # noqa: E402
from accident_rag.pipeline import NO_RESULT, RAGPipeline  # noqa: E402
from accident_rag.retrieval.base import Hit  # noqa: E402

ACCIDENTS = pd.DataFrame(
    {
        "numero_aria": [10, 20, 30],
        "titre": ["Fuite d'ammoniac", "Incendie d'entrepôt", "Explosion de silo"],
        "date": pd.to_datetime(["2006-03-12", None, "1999-07-01"]),
        "url": [f"https://exemple.fr/{i}" for i in (10, 20, 30)],
        "contenu": ["Récit 10.", "Récit 20.", "Récit 30."],
        "causes_premieres": [["Rupture"], [], ["Défauts matériels"]],
        "equipements": [["Flexible"], [], []],
    }
)


class FixedRetriever:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=10):
        return [Hit(i, 1.0 / rank) for rank, i in enumerate(self.ids, start=1)][:k]


class FakeGenerator:
    def __init__(self, answer="Fuite lors du dépotage |[ARIA 10]|. Voir [ARIA 99].", fail=False):
        self.answer = answer
        self.fail = fail

    def stream(self, messages):
        if self.fail:
            raise ConnectionError("Ollama injoignable")
        yield from self.answer.split("|")


def make_client(ids=(10, 30), generator=None, ollama=True) -> TestClient:
    pipeline = RAGPipeline(FixedRetriever(list(ids)), generator or FakeGenerator(), ACCIDENTS)
    app = create_app(pipeline_factory=lambda: pipeline, check_ollama=lambda: ollama)
    return TestClient(app)


def read_events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line]


def test_health():
    with make_client(ollama=False) as client:
        body = client.get("/health").json()
    assert body == {"statut": "ok", "accidents_indexes": 3, "ollama": False}


def test_search_renvoie_les_accidents_sans_le_recit():
    with make_client(ids=(30, 10, 20)) as client:
        response = client.post("/search", json={"question": "explosion de silo", "k": 2})
    assert response.status_code == 200
    accidents = response.json()["accidents"]
    assert [a["numero_aria"] for a in accidents] == [30, 10]
    assert accidents[0] == {
        "numero_aria": 30,
        "titre": "Explosion de silo",
        "date": "01/07/1999",
        "url": "https://exemple.fr/30",
        "score": 1.0,
    }


def test_question_trop_courte_refusee():
    with make_client() as client:
        assert client.post("/search", json={"question": "a"}).status_code == 422
        assert client.post("/ask", json={"question": "fuite", "k": 0}).status_code == 422


def test_ask_en_flux():
    with make_client() as client:
        response = client.post("/ask", json={"question": "dépotage d'ammoniac"})
    assert response.headers["content-type"].startswith("application/x-ndjson")

    events = read_events(response)
    assert [e["type"] for e in events] == ["accidents", "texte", "texte", "texte", "fin"]
    assert [a["numero_aria"] for a in events[0]["accidents"]] == [10, 30]
    assert "contenu" not in events[0]["accidents"][0]  # le récit complet n'est pas renvoyé
    assert "".join(e["texte"] for e in events if e["type"] == "texte").startswith("Fuite")
    assert events[-1]["citations"] == [10]
    assert events[-1]["citations_inventees"] == [99]


def test_ask_sans_flux():
    with make_client() as client:
        body = client.post("/ask", json={"question": "dépotage", "stream": False}).json()
    assert body["reponse"] == "Fuite lors du dépotage [ARIA 10]. Voir [ARIA 99]."
    assert [a["numero_aria"] for a in body["accidents"]] == [10, 30]
    assert body["citations"] == [10]
    assert body["citations_inventees"] == [99]
    assert set(body["durees"]) == {"recherche", "generation"}


def test_ask_sans_accident_trouve():
    with make_client(ids=()) as client:
        body = client.post("/ask", json={"question": "rien", "stream": False}).json()
    assert body["reponse"] == NO_RESULT
    assert body["accidents"] == []


def test_ask_ollama_injoignable():
    generator = FakeGenerator(fail=True)
    with make_client(generator=generator) as client:
        assert client.post("/ask", json={"question": "fuite", "stream": False}).status_code == 503
        events = read_events(client.post("/ask", json={"question": "fuite"}))
    assert events[0]["type"] == "accidents"  # la recherche a abouti avant l'erreur
    assert events[-1]["type"] == "erreur"
    assert "Ollama injoignable" in events[-1]["detail"]


def access_log(path: str) -> logging.LogRecord:
    """Ligne de journal telle qu'uvicorn l'écrit pour chaque requête."""
    message = '%s - "%s %s HTTP/%s" %d'
    args = ("127.0.0.1:40960", "GET", path, "1.1", 200)
    return logging.LogRecord("uvicorn.access", logging.INFO, "", 0, message, args, None)


def test_les_controles_de_sante_ne_sont_pas_journalises():
    log_filter = HideHealthChecks()
    assert not log_filter.filter(access_log("/health"))
    assert log_filter.filter(access_log("/search"))
