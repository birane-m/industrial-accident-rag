"""Recherche par mots-clés avec BM25.

BM25 donne à chaque document un score qui augmente avec le nombre d'occurrences des mots de
la requête, d'autant plus que ces mots sont rares dans le corpus (idf). Deux paramètres :
- k1 limite l'effet des répétitions : le 10e « incendie » d'un récit compte peu ;
- b pénalise les longs documents, qui contiennent plus de mots par simple effet de taille.

Le calcul des scores est confié à la bibliothèque bm25s ; la tokenisation (text.py) et le
classement des résultats sont faits ici.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import bm25s
import numpy as np

from accident_rag.retrieval.base import Hit
from accident_rag.text import tokenize

SETTINGS_FILE = "retriever.json"


class BM25Retriever:
    """Index BM25 sur les récits d'accidents."""

    def __init__(self, stem: bool = True, k1: float = 1.5, b: float = 0.75):
        self.stem = stem
        self.k1 = k1
        self.b = b
        self.ids: np.ndarray | None = None  # numéro ARIA de chaque document, dans l'ordre
        self._index: bm25s.BM25 | None = None

    def build(self, ids: Sequence[int], texts: Sequence[str]) -> "BM25Retriever":
        """Construit l'index à partir des numéros ARIA et des textes correspondants."""
        if len(ids) != len(texts):
            raise ValueError("ids et texts doivent avoir la même longueur")
        corpus_tokens = [tokenize(text, stem=self.stem) for text in texts]
        self._index = bm25s.BM25(k1=self.k1, b=self.b)
        self._index.index(corpus_tokens, show_progress=False)
        self.ids = np.asarray(ids)
        return self

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Renvoie au plus k accidents, du score le plus élevé au plus faible.

        Les documents qui ne partagent aucun mot avec la requête (score nul) ne sont jamais
        renvoyés : une requête sans aucun mot connu renvoie donc une liste vide.
        """
        if self._index is None:
            raise RuntimeError("Index non construit : appeler build() ou load() d'abord")

        # On ne garde que les mots présents dans le vocabulaire de l'index.
        tokens = [t for t in tokenize(query, stem=self.stem) if t in self._index.vocab_dict]
        if not tokens:
            return []

        scores = self._index.get_scores(tokens)  # un score par document
        # Tri stable : à score égal, l'ordre de l'index est conservé (résultats reproductibles).
        best = np.argsort(-scores, kind="stable")[:k]
        return [Hit(int(self.ids[i]), float(scores[i])) for i in best if scores[i] > 0]

    def save(self, directory: Path | str) -> None:
        """Enregistre l'index (fichiers bm25s) et les réglages dans un dossier."""
        if self._index is None:
            raise RuntimeError("Rien à enregistrer : l'index n'est pas construit")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._index.save(str(directory), show_progress=False)
        settings = {"stem": self.stem, "k1": self.k1, "b": self.b, "ids": self.ids.tolist()}
        (directory / SETTINGS_FILE).write_text(json.dumps(settings), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path | str) -> "BM25Retriever":
        """Recharge un index enregistré avec save()."""
        directory = Path(directory)
        settings = json.loads((directory / SETTINGS_FILE).read_text(encoding="utf-8"))
        retriever = cls(stem=settings["stem"], k1=settings["k1"], b=settings["b"])
        retriever._index = bm25s.BM25.load(str(directory), show_progress=False)
        retriever.ids = np.asarray(settings["ids"])
        return retriever
