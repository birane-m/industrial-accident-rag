"""Calcule les embeddings de tous les récits avec un modèle servi par Ollama.

Usage :
    uv run python scripts/build_embeddings.py --benchmark 500   # mesure la vitesse, n'écrit rien
    uv run python scripts/build_embeddings.py                   # modèle par défaut (bge-m3)
    uv run python scripts/build_embeddings.py --model qwen3-embedding

Le calcul peut être interrompu (Ctrl+C, mise en veille) : relancer la même commande le reprend.
Ollama doit être lancé et le modèle téléchargé (ollama pull bge-m3).
"""

import argparse
import sys

from accident_rag.config import load_config, project_path
from accident_rag.data import document_text, load_processed
from accident_rag.embeddings import OllamaEmbedder
from accident_rag.indexing import benchmark, embed_corpus, format_duration
from accident_rag.retrieval.dense import DenseRetriever


def main() -> int:
    config = load_config()
    settings = config["embeddings"]

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        default=settings["default_model"],
        choices=sorted(settings["models"]),
        help="modèle à utiliser (clé de la section embeddings.models de config.yaml)",
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        metavar="N",
        help="mesurer la vitesse sur N récits et estimer la durée totale, sans rien enregistrer",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=settings.get("num_thread"),
        help="nombre de fils de calcul demandés à Ollama (par défaut : son propre choix)",
    )
    parser.add_argument(
        "--query",
        default="fuite d'ammoniac lors du dépotage d'un camion-citerne",
        help="requête de démonstration lancée après le calcul",
    )
    args = parser.parse_args()
    model = settings["models"][args.model]

    processed_path = project_path(config["data"]["processed_path"])
    if not processed_path.exists():
        print(f"Fichier introuvable : {processed_path}\nLancer d'abord scripts/prepare_data.py")
        return 1
    df = load_processed(processed_path)
    texts = document_text(df).tolist()

    # Vérifie dès le départ qu'Ollama répond et que le modèle est disponible.
    embedder = OllamaEmbedder(model["name"], host=settings["ollama_host"], num_thread=args.threads)
    try:
        dimension = embedder.embed(["test"]).shape[1]
    except Exception as error:  # connexion refusée, modèle absent...
        print(f"Impossible d'utiliser le modèle {model['name']} via Ollama : {error}")
        print("Vérifier qu'Ollama est lancé et que le modèle est téléchargé :")
        print(f"  ollama pull {model['name']}")
        return 1
    threads = args.threads or "choix d'Ollama"
    print(f"Modèle {model['name']} : vecteurs de dimension {dimension}, fils de calcul : {threads}")

    if args.benchmark:
        rate = benchmark(embedder, texts, n=args.benchmark, batch_size=settings["batch_size"])
        print(f"Vitesse mesurée sur {args.benchmark} récits : {rate:.1f} récits/s")
        print(f"Durée estimée pour {len(texts)} récits : {format_duration(len(texts) / rate)}")
        return 0

    directory = project_path(settings["index_dir"]) / args.model
    vectors = embed_corpus(
        embedder,
        df["numero_aria"].tolist(),
        texts,
        directory,
        model=model["name"],
        batch_size=settings["batch_size"],
        checkpoint_every=settings["checkpoint_every"],
    )

    # Requête de démonstration : vérifie à l'œil que les résultats ont du sens.
    retriever = DenseRetriever(
        embedder, df["numero_aria"].tolist(), vectors, query_prefix=model["query_prefix"]
    )
    titles = df.set_index("numero_aria")["titre"]
    print(f"\nRequête : « {args.query} »")
    for rank, hit in enumerate(retriever.search(args.query, k=5), start=1):
        title = titles[hit.numero_aria]
        print(f"  {rank}. ARIA {hit.numero_aria} (cosinus {hit.score:.3f}) : {title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
