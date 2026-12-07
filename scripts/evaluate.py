"""Évalue les méthodes de recherche sur le jeu de questions et compare leurs résultats.

Usage :
    uv run python scripts/evaluate.py                    # toutes les méthodes disponibles
    uv run python scripts/evaluate.py --methods bm25 hybride
    uv run python scripts/evaluate.py --questions eval/questions_v1.jsonl

Méthodes : bm25, chaque modèle d'embeddings dont l'index existe dans data/index/, et
« hybride » (fusion RRF des méthodes listées dans config.yaml, section retrieval.hybrid).
Résultats écrits dans resultats/ : un résumé par méthode et le détail par question.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from accident_rag.config import load_config, project_path
from accident_rag.data import load_processed
from accident_rag.embeddings import OllamaEmbedder
from accident_rag.evaluation.relevance import LabelRelevance
from accident_rag.evaluation.runner import evaluate_retriever, random_baseline
from accident_rag.retrieval.bm25 import BM25Retriever
from accident_rag.retrieval.dense import DenseRetriever
from accident_rag.retrieval.hybrid import HybridRetriever


def available_methods(config: dict) -> dict:
    """Associe à chaque méthode disponible une fonction qui charge son moteur de recherche.

    Les moteurs sont chargés une seule fois, puis réutilisés (par exemple par la méthode
    hybride, qui combine BM25 et bge-m3 déjà chargés).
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

    loaded = {}

    def get(name):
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


def main() -> int:
    config = load_config()
    settings = config["evaluation"]
    methods = available_methods(config)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", choices=sorted(methods), default=sorted(methods))
    parser.add_argument(
        "--questions",
        type=Path,
        default=project_path(settings["questions_path"]),
        help="fichier de questions (par défaut celui de config.yaml)",
    )
    args = parser.parse_args()

    if not args.questions.exists():
        print(f"Questions introuvables : {args.questions}\nLancer scripts/build_eval_set.py")
        return 1
    questions = pd.read_json(args.questions, lines=True)
    relevance = LabelRelevance(load_processed(project_path(config["data"]["processed_path"])))
    print(f"{len(questions)} questions ({args.questions.name}), ", end="")
    print(f"{len(relevance.labels)} accidents jugeables\n")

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

    # Un fichier de résultats par jeu de questions : evaluation_recherche_questions.csv...
    results_dir = project_path(settings["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = f"evaluation_recherche_{args.questions.stem}"
    summary.round(4).to_csv(results_dir / f"{stem}.csv")
    detail.to_csv(results_dir / f"{stem}_detail.csv", index=False)

    print("\n" + summary.round(3).to_string(na_rep="-"))
    print(f"\nRésultats enregistrés dans {results_dir}/{stem}*.csv")
    print(
        "MRR et rappel@k : l'accident d'origine est-il retrouvé, et à quel rang ?\n"
        "nDCG@10 et recouvrement@10 : les 10 premiers accidents ont-ils des labels proches ?\n"
        "La ligne « hasard » donne le recouvrement d'accidents tirés au hasard."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
