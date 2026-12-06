"""Évalue les méthodes de recherche sur le jeu de questions et compare leurs résultats.

Usage :
    uv run python scripts/evaluate.py                    # toutes les méthodes disponibles
    uv run python scripts/evaluate.py --methods bm25 bge-m3

Méthodes : bm25, et chaque modèle d'embeddings dont l'index existe dans data/index/.
Résultats écrits dans resultats/ : un résumé par méthode et le détail par question.
"""

import argparse
import sys
import time

import pandas as pd

from accident_rag.config import load_config, project_path
from accident_rag.data import load_processed
from accident_rag.embeddings import OllamaEmbedder
from accident_rag.evaluation.relevance import LabelRelevance
from accident_rag.evaluation.runner import evaluate_retriever, random_baseline
from accident_rag.retrieval.bm25 import BM25Retriever
from accident_rag.retrieval.dense import DenseRetriever


def available_methods(config: dict) -> dict:
    """Associe à chaque méthode disponible une fonction qui charge son moteur de recherche."""
    methods = {}
    bm25_dir = project_path(config["retrieval"]["bm25"]["index_dir"])
    if bm25_dir.exists():
        methods["bm25"] = lambda: BM25Retriever.load(bm25_dir)

    settings = config["embeddings"]
    for key, model in settings["models"].items():
        directory = project_path(settings["index_dir"]) / key
        if (directory / "embeddings.npy").exists():

            def load(directory=directory, model=model):
                embedder = OllamaEmbedder(model["name"], host=settings["ollama_host"])
                return DenseRetriever.load(directory, embedder, model["query_prefix"])

            methods[key] = load
    return methods


def main() -> int:
    config = load_config()
    settings = config["evaluation"]
    methods = available_methods(config)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", choices=sorted(methods), default=sorted(methods))
    args = parser.parse_args()

    questions_path = project_path(settings["questions_path"])
    if not questions_path.exists():
        print(f"Questions introuvables : {questions_path}\nLancer scripts/build_eval_set.py")
        return 1
    questions = pd.read_json(questions_path, lines=True)
    relevance = LabelRelevance(load_processed(project_path(config["data"]["processed_path"])))
    print(f"{len(questions)} questions, {len(relevance.labels)} accidents jugeables\n")

    details = []
    for name in args.methods:
        start = time.perf_counter()
        retriever = methods[name]()
        results = evaluate_retriever(retriever, questions, relevance, depth=settings["depth"])
        details.append(results.assign(methode=name))
        print(f"{name} évalué en {time.perf_counter() - start:.0f} s")

    detail = pd.concat(details, ignore_index=True)
    summary = (
        detail.drop(columns=["id", "source"])
        .groupby("methode", sort=False)
        .mean()
        .rename(columns={"rang_reciproque": "MRR"})
    )
    summary.loc["hasard", "recouvrement@10"] = random_baseline(questions, relevance)

    results_dir = project_path(settings["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(results_dir / "evaluation_recherche.csv")
    detail.to_csv(results_dir / "evaluation_recherche_detail.csv", index=False)

    print("\n" + summary.round(3).to_string(na_rep="-"))
    print(f"\nRésultats enregistrés dans {results_dir}")
    print(
        "MRR et rappel@k : l'accident d'origine est-il retrouvé, et à quel rang ?\n"
        "nDCG@10 et recouvrement@10 : les 10 premiers accidents ont-ils des labels proches ?\n"
        "La ligne « hasard » donne le recouvrement d'accidents tirés au hasard."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
