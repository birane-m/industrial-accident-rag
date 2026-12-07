"""Chargement des moteurs de recherche à partir de la configuration.

Utilisé par l'évaluation, par la ligne de commande et par l'API : chaque moteur est chargé
une seule fois, puis réutilisé (la méthode hybride réutilise BM25 et bge-m3 déjà chargés).
"""

from collections.abc import Callable

from accident_rag.config import project_path
from accident_rag.embeddings import OllamaEmbedder
from accident_rag.retrieval.base import Retriever
from accident_rag.retrieval.bm25 import BM25Retriever
from accident_rag.retrieval.dense import DenseRetriever
from accident_rag.retrieval.hybrid import HybridRetriever


def retriever_loaders(config: dict) -> dict[str, Callable[[], Retriever]]:
    """Associe à chaque méthode disponible une fonction qui charge son moteur de recherche.

    Méthodes : bm25 (si l'index existe), chaque modèle d'embeddings dont les vecteurs ont été
    calculés, et « hybride » si toutes les méthodes qu'elle combine sont disponibles.
    """
    loaders = {}
    bm25_dir = project_path(config["retrieval"]["bm25"]["index_dir"])
    if bm25_dir.exists():
        loaders["bm25"] = lambda: BM25Retriever.load(bm25_dir)

    settings = config["embeddings"]
    for key, model in settings["models"].items():
        directory = project_path(settings["index_dir"]) / key
        if (directory / "embeddings.npy").exists():

            def load(directory=directory, model=model):
                embedder = OllamaEmbedder(model["name"], host=settings["ollama_host"])
                return DenseRetriever.load(directory, embedder, model["query_prefix"])

            loaders[key] = load

    loaded: dict[str, Retriever] = {}

    def get(name: str) -> Retriever:
        if name not in loaded:
            loaded[name] = loaders[name]()
        return loaded[name]

    methods = {name: (lambda name=name: get(name)) for name in loaders}

    hybrid = config["retrieval"]["hybrid"]
    if all(name in loaders for name in hybrid["methods"]):
        methods["hybride"] = lambda: HybridRetriever(
            [get(name) for name in hybrid["methods"]],
            rrf_k=hybrid["rrf_k"],
            depth=config["evaluation"]["depth"],
        )
    return methods


def load_retriever(config: dict, name: str) -> Retriever:
    """Charge une méthode de recherche par son nom (bm25, bge-m3, hybride...)."""
    loaders = retriever_loaders(config)
    if name not in loaders:
        available = ", ".join(sorted(loaders)) or "aucune"
        raise ValueError(f"Méthode « {name} » indisponible (disponibles : {available})")
    return loaders[name]()
