"""Génère des réponses pour l'évaluation de la fidélité et prépare leur relecture à la main.

Usage :
    uv run python scripts/build_faithfulness_review.py

1. Tire au hasard 30 questions du jeu d'évaluation et génère la réponse de l'outil pour
   chacune (environ 2 minutes par réponse sur processeur). Les réponses sont enregistrées au
   fur et à mesure : en cas d'interruption, relancer la commande reprend où elle s'était arrêtée.
2. Écrit le document de relecture (chaque réponse avec, en face, les accidents fournis) et la
   grille d'annotation (une ligne par affirmation, colonne « verdict » à remplir : S, P ou N).

La grille n'est jamais écrasée si elle existe déjà : elle contient le travail de relecture.
"""

import json
import random
import sys
import time

import pandas as pd

from accident_rag.config import load_config, project_path
from accident_rag.data import load_processed
from accident_rag.evaluation.faithfulness import (
    cited_sources_text,
    review_markdown,
    split_claims,
)
from accident_rag.generation import OllamaGenerator
from accident_rag.indexing import format_duration
from accident_rag.pipeline import RAGPipeline, accident_record
from accident_rag.retrieval.factory import load_retriever


def main() -> int:
    config = load_config()
    generation = config["generation"]
    settings = config["evaluation"]["faithfulness"]
    answers_path = project_path(settings["answers_path"])
    review_path = project_path(settings["review_path"])
    grid_path = project_path(settings["grid_path"])

    questions = pd.read_json(project_path(config["evaluation"]["questions_path"]), lines=True)
    chosen = sorted(random.Random(settings["seed"]).sample(list(questions["id"]), settings["n"]))
    questions = questions.set_index("id").loc[chosen]

    accidents = load_processed(project_path(config["data"]["processed_path"]))
    generator = OllamaGenerator(
        generation["model"],
        host=config["embeddings"]["ollama_host"],
        temperature=generation["temperature"],
        num_ctx=generation["num_ctx"],
    )
    retriever = load_retriever(config, generation["retriever"])
    pipeline = RAGPipeline(retriever, generator, accidents, k=generation["k"])

    # 1. Génération des réponses, reprenable.
    done = set()
    if answers_path.exists():
        done = {json.loads(line)["id"] for line in answers_path.read_text("utf-8").splitlines()}
    todo = [qid for qid in chosen if qid not in done]
    print(f"{len(chosen)} questions, {len(done)} réponses déjà générées, {len(todo)} à générer")
    start = time.perf_counter()
    with open(answers_path, "a", encoding="utf-8") as f:
        for count, qid in enumerate(todo, start=1):
            answer = pipeline.answer(questions.loc[qid, "question"])
            record = {
                "id": qid,
                "question": answer.question,
                "source": int(questions.loc[qid, "source"]),
                "accidents": [a["numero_aria"] for a in answer.accidents],
                "text": answer.text,
                "cited": answer.cited,
                "invalid_citations": answer.invalid_citations,
                "durations": answer.durations,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            remaining = (len(todo) - count) * (time.perf_counter() - start) / count
            print(f"[{count}/{len(todo)}, reste {format_duration(remaining)}] {qid}")

    records = [json.loads(line) for line in answers_path.read_text("utf-8").splitlines()]
    by_number = accidents.set_index("numero_aria")

    # 2. Document de relecture : réponse et accidents fournis, côte à côte.
    sections = [
        "# Relecture de la fidélité des réponses",
        "",
        "Pour chaque affirmation de la grille, vérifier qu'elle figure dans les accidents cités",
        "(récit et labels du BARPI), puis noter le verdict :",
        "",
        "- **S** (soutenue) : le contenu est écrit dans le récit ou les labels. Une mesure qui est",
        "  l'inverse direct d'une cause écrite compte comme S (cause « sur-remplissage », mesure",
        "  « ne pas dépasser la capacité »).",
        "- **P** (partiellement soutenue) : l'essentiel figure dans les accidents, mais un détail",
        "  est inexact ou ajouté, une citation est fausse parmi plusieurs, ou il s'agit d'une",
        "  déduction tirée d'un fait du récit (« vérifier l'étanchéité » après une fuite).",
        "- **N** (non soutenue) : le contenu est absent des accidents cités ou contredit par eux.",
        "",
    ]
    for record in records:
        provided = [accident_record(by_number.loc[n]) for n in record["accidents"]]
        sections.append(review_markdown(record, provided))
    review_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"\nDocument de relecture : {review_path}")

    # 3. Grille d'annotation, une ligne par affirmation (jamais écrasée).
    if grid_path.exists():
        print(f"Grille déjà présente, conservée : {grid_path}")
    else:
        rows = []
        for record in records:
            provided = {n: accident_record(by_number.loc[n]) for n in record["accidents"]}
            for number, claim in enumerate(split_claims(record["text"]), start=1):
                cited = [int(n) for n in claim["citations"].split()]
                invented = [n for n in cited if n not in record["accidents"]]
                rows.append(
                    {
                        "id": record["id"],
                        "num": number,
                        "question": record["question"],
                        "partie": claim["partie"],
                        "affirmation": claim["affirmation"],
                        "verdict": "",
                        "commentaire": "",
                        # Récits des accidents cités, pour vérifier sans changer de fichier.
                        "recits_cites": cited_sources_text(claim["citations"], provided),
                        "citations": claim["citations"],
                        "suggestion": "oui" if claim["suggestion"] else "non",
                        "citations_inventees": " ".join(str(n) for n in invented),
                    }
                )
        pd.DataFrame(rows).to_csv(grid_path, index=False)
        print(f"Grille d'annotation : {grid_path} ({len(rows)} affirmations)")

    invented = sum(len(r["invalid_citations"]) for r in records)
    generation_times = [r["durations"].get("generation", 0) for r in records]
    print(f"Citations inventées détectées automatiquement : {invented}")
    print(f"Durée de génération : {pd.Series(generation_times).median():.0f} s en médiane")
    return 0


if __name__ == "__main__":
    sys.exit(main())
