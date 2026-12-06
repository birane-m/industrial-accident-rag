"""Génère les questions de test avec un modèle de langage servi par Ollama.

Usage :
    uv run python scripts/build_eval_set.py

Les questions sont écrites dans eval/questions.jsonl, une par ligne, au fur et à mesure :
si la génération est interrompue, relancer la commande reprend là où elle s'était arrêtée.
"""

import json
import sys
import time

import ollama
import pandas as pd

from accident_rag.config import load_config, project_path
from accident_rag.data import load_processed
from accident_rag.evaluation.questions import generate_question, select_sources, word_overlap
from accident_rag.indexing import format_duration


def main() -> int:
    config = load_config()
    settings = config["evaluation"]
    model = config["generation"]["model"]
    output = project_path(settings["questions_path"])
    output.parent.mkdir(parents=True, exist_ok=True)

    df = load_processed(project_path(config["data"]["processed_path"]))
    narratives = df.set_index("numero_aria")["contenu"]
    sources = select_sources(df, settings["n_questions"], settings["seed"], settings["min_words"])

    # Reprise : on saute les accidents déjà traités.
    done = set()
    if output.exists():
        done = {json.loads(line)["source"] for line in output.read_text("utf-8").splitlines()}
    todo = [s for s in sources if s not in done]
    print(f"{len(sources)} questions prévues, {len(done)} déjà générées, {len(todo)} à générer")

    client = ollama.Client(host=config["embeddings"]["ollama_host"], timeout=600)
    start = time.perf_counter()
    with open(output, "a", encoding="utf-8") as f:
        for count, source in enumerate(todo, start=1):
            question = generate_question(client, model, narratives[source], settings["seed"])
            number = sources.index(source) + 1
            record = {"id": f"q{number:03d}", "source": source, "question": question}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()  # la ligne est sur le disque même en cas d'arrêt brutal
            remaining = (len(todo) - count) * (time.perf_counter() - start) / count
            print(f"[{count}/{len(todo)}, reste {format_duration(remaining)}] {question}")

    # Contrôle : la question reprend-elle le vocabulaire du récit ?
    questions = pd.read_json(output, lines=True)
    overlap = questions.apply(lambda q: word_overlap(q.question, narratives[q.source]), axis=1)
    words = questions["question"].str.split().map(len)
    print(f"\n{len(questions)} questions dans {output}")
    print(f"Longueur : {words.median():.0f} mots en médiane (de {words.min()} à {words.max()})")
    print(
        f"Mots de la question présents dans le récit : {overlap.median():.0%} en médiane, "
        f"plus de 70 % pour {(overlap > 0.7).sum()} questions"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
