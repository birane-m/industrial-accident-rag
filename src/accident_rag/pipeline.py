"""Le pipeline RAG complet : question → recherche → génération → contrôle des citations."""

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import pandas as pd

from accident_rag.generation import build_messages, check_citations
from accident_rag.retrieval.base import Retriever

NO_RESULT = "Aucun accident de la base ARIA ne correspond à cette description."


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
        generator : modèle de langage, avec une méthode stream(messages) qui produit la
            réponse morceau par morceau.
        accidents : tableau propre des accidents (load_processed), pour retrouver leurs
            informations à partir de leur numéro ARIA.
        k : nombre d'accidents fournis au modèle (modifiable à chaque question).
        """
        self.retriever = retriever
        self.generator = generator
        self.accidents = accidents.set_index("numero_aria")
        self.k = k

    def retrieve(self, question: str, k: int | None = None) -> list[dict]:
        """Les k accidents les plus proches de la question, avec leurs informations."""
        hits = self.retriever.search(question, k=k or self.k)
        return [
            {**accident_record(self.accidents.loc[hit.numero_aria]), "score": hit.score}
            for hit in hits
        ]

    def stream(self, question: str, k: int | None = None) -> Iterator[dict]:
        """Répond à une question sous forme d'une suite d'événements, au fil de l'eau.

        Trois types d'événements, dans cet ordre :
        - {"type": "accidents", "accidents": [...]} : les accidents retrouvés, dès la fin de
          la recherche (environ une seconde) ;
        - {"type": "texte", "texte": "..."} : un morceau de la réponse, autant de fois que
          nécessaire pendant la rédaction ;
        - {"type": "fin", "citations": [...], "citations_inventees": [...], "durees": {...}} :
          le contrôle des citations et les durées, une fois la réponse terminée.
        C'est ce qui permet à l'API d'afficher la réponse pendant qu'elle s'écrit.
        """
        start = time.perf_counter()
        accidents = self.retrieve(question, k)
        durations = {"recherche": time.perf_counter() - start}
        yield {"type": "accidents", "accidents": accidents}

        if not accidents:
            yield {"type": "texte", "texte": NO_RESULT}
            yield {"type": "fin", "citations": [], "citations_inventees": [], "durees": durations}
            return

        start = time.perf_counter()
        pieces = []
        for piece in self.generator.stream(build_messages(question, accidents)):
            if not piece:  # Ollama termine par un morceau vide : inutile de l'envoyer
                continue
            pieces.append(piece)
            yield {"type": "texte", "texte": piece}
        durations["generation"] = time.perf_counter() - start

        cited, invalid = check_citations("".join(pieces), [a["numero_aria"] for a in accidents])
        yield {
            "type": "fin",
            "citations": cited,
            "citations_inventees": invalid,
            "durees": durations,
        }

    def answer(
        self,
        question: str,
        on_token: Callable[[str], None] | None = None,
        k: int | None = None,
    ) -> Answer:
        """Répond à une question en une fois (en s'appuyant sur stream).

        on_token : si fourni, chaque morceau de la réponse lui est transmis dès son arrivée.
        """
        accidents, pieces, end = [], [], {}
        for event in self.stream(question, k):
            if event["type"] == "accidents":
                accidents = event["accidents"]
            elif event["type"] == "texte":
                pieces.append(event["texte"])
                if on_token:
                    on_token(event["texte"])
            else:
                end = event
        return Answer(
            question,
            accidents,
            "".join(pieces),
            cited=end["citations"],
            invalid_citations=end["citations_inventees"],
            durations=end["durees"],
        )
