"""Calcul des embeddings (représentations vectorielles des textes) avec Ollama.

Un modèle d'embeddings transforme un texte en vecteur de nombres, de sorte que deux textes de
sens proche donnent des vecteurs proches, même s'ils n'emploient pas les mêmes mots.
Le reste du projet ne connaît que la méthode `embed` : changer de modèle se fait dans
config.yaml, et changer de fournisseur demanderait seulement une autre classe avec la même
méthode.
"""

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Ce que doit savoir faire un modèle d'embeddings."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Renvoie une matrice (nombre de textes x dimension), une ligne normalisée par texte."""
        ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalise chaque ligne à une longueur de 1.

    Entre vecteurs normalisés, le produit scalaire est égal à la similarité cosinus : c'est ce
    qui permet d'utiliser un index FAISS par produit scalaire (IndexFlatIP).
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)  # évite une division par zéro


class OllamaEmbedder:
    """Embeddings calculés par un modèle servi localement par Ollama."""

    def __init__(
        self,
        model: str,
        host: str | None = None,
        num_thread: int | None = None,
        timeout: float = 600,
        client=None,
    ):
        """
        model : nom du modèle dans Ollama (par exemple « bge-m3 »).
        host : adresse du serveur Ollama (None : adresse par défaut).
        num_thread : nombre de fils de calcul demandés à Ollama (None : son propre choix).
        timeout : délai maximal d'une requête, en secondes. Sans lui, une requête bloquée
            ferait attendre le programme indéfiniment.
        client : client à utiliser à la place du client Ollama (pour les tests).
        """
        self.model = model
        self.options = {"num_thread": num_thread} if num_thread else None
        if client is None:
            import ollama  # importé ici : les tests peuvent fournir un faux client

            client = ollama.Client(host=host, timeout=timeout)
        self.client = client

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Envoie un lot de textes à Ollama et renvoie leurs embeddings normalisés."""
        if len(texts) == 0:
            raise ValueError("Aucun texte à encoder")
        # keep_alive garde le modèle en mémoire entre deux lots (sinon Ollama peut le décharger).
        response = self.client.embed(
            model=self.model, input=list(texts), options=self.options, keep_alive="10m"
        )
        return normalize(np.asarray(response.embeddings, dtype=np.float32))
