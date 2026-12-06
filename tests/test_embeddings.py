"""Tests de l'appel à Ollama (avec un faux client) et de la normalisation."""

from types import SimpleNamespace

import numpy as np
import pytest

from accident_rag.embeddings import OllamaEmbedder, normalize


def test_normalize_longueur_un():
    vectors = normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], [0.6, 0.8])


def test_normalize_vecteur_nul_sans_erreur():
    assert np.allclose(normalize(np.zeros((1, 3))), 0.0)


class FakeOllamaClient:
    """Imite ollama.Client.embed : renvoie un objet avec un attribut `embeddings`."""

    def __init__(self):
        self.requests = []

    def embed(self, model, input, options=None, keep_alive=None):
        self.requests.append({"model": model, "input": input, "options": options})
        return SimpleNamespace(embeddings=[[float(len(text)), 1.0] for text in input])


def test_ollama_embedder_envoie_le_lot_et_normalise():
    client = FakeOllamaClient()
    embedder = OllamaEmbedder("bge-m3", client=client)
    vectors = embedder.embed(["abc", "abcdef"])
    assert client.requests == [{"model": "bge-m3", "input": ["abc", "abcdef"], "options": None}]
    assert vectors.shape == (2, 2)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_ollama_embedder_nombre_de_fils():
    client = FakeOllamaClient()
    OllamaEmbedder("bge-m3", num_thread=8, client=client).embed(["abc"])
    assert client.requests[0]["options"] == {"num_thread": 8}


def test_ollama_embedder_lot_vide():
    with pytest.raises(ValueError):
        OllamaEmbedder("bge-m3", client=FakeOllamaClient()).embed([])
