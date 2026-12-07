"""Le pipeline RAG complet : question → recherche → génération → contrôle des citations."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from accident_rag.generation import build_messages, check_citations
from accident_rag.retrieval.base import Retriever


@dataclass
class Answer:
    """Résultat complet d'une question : accidents retrouvés, réponse et contrôles."""

    question: str
    accidents: list[dict]  # accidents fournis au modèle, du plus proche au moins proche
    text: str  # réponse rédigée par le modèle
    cited: list[int] = field(default_factory=list)  # numéros ARIA cités et fournis
    invalid_citations: list[int] = field(default_factory=list)  # cités mais non fournis
    durations: dict[str, float] = field(default_factory=dict)  # secondes par étape

    def sources_markdown(self) -> str:
        """Liste des accidents fournis, avec leur lien vers la fiche officielle ARIA.

        Construite à partir des données, jamais par le modèle : un lien ne peut pas être
        inventé. Les accidents cités dans la réponse sont marqués.
        """
        lines = []
        for accident in self.accidents:
            mark = " (cité)" if accident["numero_aria"] in self.cited else ""
            lines.append(
                f"- [ARIA {accident['numero_aria']}]({accident['url']}) : "
                f"{accident['titre']} ({accident['date']}){mark}"
            )
        return "\n".join(lines)


def accident_record(row: pd.Series) -> dict:
    """Informations d'un accident utiles à la génération et à l'affichage."""
    date = row["date"].strftime("%d/%m/%Y") if pd.notna(row["date"]) else "date inconnue"
    return {
        "numero_aria": int(row.name),
        "titre": row["titre"],
        "date": date,
        "url": row["url"],
        "contenu": row["contenu"],
        "causes_premieres": list(row["causes_premieres"]),
        "equipements": list(row["equipements"]),
    }


class RAGPipeline:
    """Enchaîne recherche, génération et contrôle des citations."""

    def __init__(self, retriever: Retriever, generator, accidents: pd.DataFrame, k: int = 5):
        """
        retriever : méthode de recherche (hybride par défaut).
        generator : modèle de langage, avec une méthode generate(messages, on_token).
        accidents : tableau propre des accidents (load_processed), pour retrouver leurs
            informations à partir de leur numéro ARIA.
        k : nombre d'accidents fournis au modèle.
        """
        self.retriever = retriever
        self.generator = generator
        self.accidents = accidents.set_index("numero_aria")
        self.k = k

    def retrieve(self, question: str) -> list[dict]:
        """Les k accidents les plus proches de la question, avec leurs informations."""
        hits = self.retriever.search(question, k=self.k)
        return [
            {**accident_record(self.accidents.loc[hit.numero_aria]), "score": hit.score}
            for hit in hits
        ]

    def answer(self, question: str, on_token: Callable[[str], None] | None = None) -> Answer:
        """Répond à une question : recherche, génération, puis contrôle des citations."""
        start = time.perf_counter()
        accidents = self.retrieve(question)
        retrieval_time = time.perf_counter() - start

        if not accidents:
            text = "Aucun accident de la base ARIA ne correspond à cette description."
            return Answer(question, [], text, durations={"recherche": retrieval_time})

        start = time.perf_counter()
        text = self.generator.generate(build_messages(question, accidents), on_token=on_token)
        generation_time = time.perf_counter() - start

        cited, invalid = check_citations(text, [a["numero_aria"] for a in accidents])
        return Answer(
            question,
            accidents,
            text,
            cited=cited,
            invalid_citations=invalid,
            durations={"recherche": retrieval_time, "generation": generation_time},
        )
