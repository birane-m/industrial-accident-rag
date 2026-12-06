"""Construit l'index de recherche BM25 et l'enregistre dans data/index/bm25.

Usage :
    uv run python scripts/build_index.py
    uv run python scripts/build_index.py --query "fuite d'ammoniac lors d'un dépotage"
"""

import argparse
import sys
import time

from accident_rag.config import load_config, project_path
from accident_rag.data import document_text, load_processed
from accident_rag.retrieval.bm25 import BM25Retriever


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--query",
        default="fuite d'ammoniac lors du dépotage d'un camion-citerne",
        help="requête de démonstration lancée après la construction",
    )
    args = parser.parse_args()

    config = load_config()
    settings = config["retrieval"]["bm25"]
    processed_path = project_path(config["data"]["processed_path"])
    if not processed_path.exists():
        print(f"Fichier introuvable : {processed_path}\nLancer d'abord scripts/prepare_data.py")
        return 1

    df = load_processed(processed_path)
    texts = document_text(df)

    start = time.perf_counter()
    retriever = BM25Retriever(stem=settings["stem"], k1=settings["k1"], b=settings["b"])
    retriever.build(df["numero_aria"].tolist(), texts.tolist())
    print(f"Index BM25 construit sur {len(df)} accidents en {time.perf_counter() - start:.1f} s")

    index_dir = project_path(settings["index_dir"])
    retriever.save(index_dir)
    print(f"Index enregistré : {index_dir}")

    # Requête de démonstration : vérifie à l'œil que les résultats ont du sens.
    start = time.perf_counter()
    hits = retriever.search(args.query, k=5)
    elapsed_ms = (time.perf_counter() - start) * 1000
    titles = df.set_index("numero_aria")["titre"]
    print(f"\nRequête : « {args.query} » ({elapsed_ms:.0f} ms)")
    for rank, hit in enumerate(hits, start=1):
        title = titles[hit.numero_aria]
        print(f"  {rank}. ARIA {hit.numero_aria} (score {hit.score:.1f}) : {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
