"""Outils partagés par les tests."""

import re
import zlib

import numpy as np
import pytest

from accident_rag.embeddings import normalize


class FakeEmbedder:
    """Faux modèle d'embeddings, sans Ollama : rapide et déterministe.

    Chaque mot est envoyé dans l'une des 64 cases du vecteur (par hachage) : deux textes qui
    partagent des mots ont donc des vecteurs proches, ce qui suffit à tester la recherche.
    """

    def __init__(self, dimension: int = 64, fail_after: int | None = None):
        self.dimension = dimension
        self.fail_after = fail_after  # simule une interruption après N appels
        self.calls: list[list[str]] = []

    def embed(self, texts):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise KeyboardInterrupt("interruption simulée")
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1
        vectors[:, 0] += 1e-3  # évite un vecteur nul pour un texte vide
        return normalize(vectors)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
