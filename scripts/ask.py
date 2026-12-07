"""Pose une question à l'outil en ligne de commande.

Usage :
    uv run python scripts/ask.py "dépotage d'ammoniac depuis un camion-citerne"
    uv run python scripts/ask.py --method bm25 "maintenance d'une canalisation de gaz"

La réponse s'affiche au fur et à mesure de sa rédaction, puis la liste des sources (avec
leurs liens vers les fiches ARIA) et le contrôle des citations.
"""

import argparse
import sys

from accident_rag.config import load_config, project_path
from accident_rag.data import load_processed
from accident_rag.generation import OllamaGenerator
from accident_rag.pipeline import RAGPipeline
from accident_rag.retrieval.factory import load_retriever


def main() -> int:
    config = load_config()
    settings = config["generation"]

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", help="situation décrite avec vos mots")
    parser.add_argument("--method", default=settings["retriever"], help="méthode de recherche")
    parser.add_argument("-k", type=int, default=settings["k"], help="accidents fournis au modèle")
    args = parser.parse_args()

    accidents = load_processed(project_path(config["data"]["processed_path"]))
    generator = OllamaGenerator(
        settings["model"],
        host=config["embeddings"]["ollama_host"],
        temperature=settings["temperature"],
        num_ctx=settings["num_ctx"],
    )
    pipeline = RAGPipeline(load_retriever(config, args.method), generator, accidents, k=args.k)

    print(f"Recherche ({args.method}) et rédaction avec {settings['model']}...\n")
    answer = pipeline.answer(args.question, on_token=lambda piece: print(piece, end="", flush=True))

    print("\n\nSources :")
    print(answer.sources_markdown())
    if answer.invalid_citations:
        numbers = ", ".join(str(n) for n in answer.invalid_citations)
        print(f"\nAttention : citations hors des accidents fournis (inventées) : {numbers}")
    else:
        print(f"\nCitations : {len(answer.cited)} accidents cités, toutes vérifiées.")
    durations = ", ".join(f"{step} {seconds:.1f} s" for step, seconds in answer.durations.items())
    print(f"Durées : {durations}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
