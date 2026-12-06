"""Recherche par similarité d'embeddings (recherche « dense »).

Chaque récit est représenté par un vecteur normalisé, calculé une fois pour toutes. Pour une
question, on calcule son vecteur et on cherche les récits dont le vecteur est le plus proche
au sens du cosinus. Avec 54 000 vecteurs, une recherche exacte (on compare la question à tous
les récits) prend quelques millisecondes : pas besoin d'index approché.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np

from accident_rag.embeddings import Embedder, normalize
from accident_rag.retrieval.base import Hit

EMBEDDINGS_FILE = "embeddings.npy"
META_FILE = "meta.json"


def save_embeddings(directory: Path | str, ids: Sequence[int], vectors: np.ndarray, model: str):
    """Enregistre la matrice des embeddings, les numéros ARIA et le nom du modèle."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / EMBEDDINGS_FILE, np.asarray(vectors, dtype=np.float32))
    meta = {"model": model, "dimension": int(vectors.shape[1]), "ids": [int(i) for i in ids]}
    (directory / META_FILE).write_text(json.dumps(meta), encoding="utf-8")


def load_embeddings(directory: Path | str) -> tuple[list[int], np.ndarray, str]:
    """Relit ce qu'a écrit save_embeddings : (numéros ARIA, matrice, nom du modèle)."""
    directory = Path(directory)
    meta = json.loads((directory / META_FILE).read_text(encoding="utf-8"))
    vectors = np.load(directory / EMBEDDINGS_FILE)
    if len(meta["ids"]) != len(vectors):
        raise ValueError(f"{directory} : nombre de numéros et de vecteurs différents")
    return meta["ids"], vectors, meta["model"]


class DenseRetriever:
    """Recherche des accidents les plus proches d'une question au sens du cosinus."""

    def __init__(
        self, embedder: Embedder, ids: Sequence[int], vectors: np.ndarray, query_prefix: str = ""
    ):
        """
        embedder : modèle utilisé pour encoder les questions (le même que pour les récits).
        ids, vectors : numéros ARIA et embeddings des récits, dans le même ordre.
        query_prefix : texte ajouté devant chaque question (consigne attendue par certains
            modèles, comme qwen3-embedding ; vide pour bge-m3). Jamais ajouté aux récits.
        """
        if len(ids) != len(vectors):
            raise ValueError("ids et vectors doivent avoir la même longueur")
        self.embedder = embedder
        self.query_prefix = query_prefix
        self.ids = np.asarray(ids)
        # Index exact par produit scalaire : sur des vecteurs normalisés, c'est le cosinus.
        vectors = np.ascontiguousarray(normalize(vectors))
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @classmethod
    def load(cls, directory: Path | str, embedder: Embedder, query_prefix: str = ""):
        """Construit le moteur de recherche à partir d'embeddings enregistrés."""
        ids, vectors, _ = load_embeddings(directory)
        return cls(embedder, ids, vectors, query_prefix=query_prefix)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Renvoie les k accidents les plus proches, du plus similaire au moins similaire."""
        if not query.strip():
            return []
        query_vector = self.embedder.embed([self.query_prefix + query])
        k = min(k, self.index.ntotal)
        scores, positions = self.index.search(np.ascontiguousarray(query_vector), k)
        return [
            Hit(int(self.ids[position]), float(score))
            for position, score in zip(positions[0], scores[0], strict=True)
            if position >= 0  # FAISS renvoie -1 quand il manque des résultats
        ]
