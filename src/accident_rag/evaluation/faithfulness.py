"""Préparation de l'évaluation de la fidélité des réponses.

Une réponse est fidèle si chacune de ses affirmations se retrouve dans les accidents qu'elle
cite. Cette vérification est faite à la main : un humain compare chaque affirmation aux récits.
Ce module découpe les réponses en affirmations et prépare les documents de relecture.

Unité d'annotation : une phrase de la réponse. Le modèle écrit tantôt des puces, tantôt des
lignes simples, tantôt un paragraphe à la suite du titre : on découpe donc en phrases, quelle
que soit la mise en forme. Dans une liste séparée par « ; » (fréquente pour les causes),
chaque élément compte comme une affirmation. Chaque affirmation reçoit un verdict :
- S (soutenue) : tout ce qu'elle dit figure dans les accidents cités ;
- P (partiellement soutenue) : l'essentiel figure, mais un détail est inexact ou ajouté ;
- N (non soutenue) : l'affirmation ne figure pas dans les accidents cités.
Les puces de la partie « Pistes complémentaires » sont des suggestions déclarées du modèle,
sans citation : elles sont comptées à part.
"""

import re

from accident_rag.generation import extract_citations, format_accident

SUGGESTIONS_SECTION = "Pistes complémentaires"
HEADING = re.compile(r"^\s*\*\*(.+?)\*\*")
BULLET = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+")
# Fin de phrase : un point (éventuellement après une citation) suivi d'une majuscule.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀÂÉÈÊÎÔÛÇ])")


def split_sentences(text: str) -> list[str]:
    """Découpe un texte en phrases, puis chaque phrase en éléments séparés par « ; »."""
    pieces = []
    for sentence in SENTENCE_END.split(text):
        pieces += [part.strip(" ;") for part in sentence.split(" ; ")]
    return [piece for piece in pieces if len(piece) > 3]


def split_claims(text: str) -> list[dict]:
    """Découpe une réponse en affirmations, avec leur partie et leurs citations.

    Une ligne de titre comme « **Causes récurrentes** : ... » ouvre une nouvelle partie ; le
    texte qui suit le titre sur la même ligne fait partie de cette partie.
    """
    claims, section = [], ""
    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            section = heading.group(1).strip(" :")
            line = line[heading.end() :]
        line = BULLET.sub("", line).strip(" :")
        if section and line:
            claims += [_claim(section, sentence) for sentence in split_sentences(line)]
    return claims


def _claim(section: str, text: str) -> dict:
    return {
        "partie": section,
        "affirmation": text,
        "citations": " ".join(str(n) for n in extract_citations(text)),
        "suggestion": section.lower().startswith(SUGGESTIONS_SECTION.lower()),
    }


def cited_sources_text(citations: str, accidents: dict[int, dict]) -> str:
    """Texte des accidents cités par une affirmation, à placer dans la grille de relecture.

    citations : numéros ARIA séparés par des espaces (colonne « citations » de la grille).
    accidents : accidents fournis au modèle pour cette question, indexés par numéro ARIA.
    Avoir le récit dans la même ligne que l'affirmation évite d'aller le chercher ailleurs.
    """
    numbers = [int(n) for n in citations.split()]
    if not numbers:
        return "(aucune citation)"
    blocks = [
        format_accident(accidents[n], max_words=10_000)
        if n in accidents
        else f"[ARIA {n}] absent des accidents fournis (citation inventée)"
        for n in numbers
    ]
    return "\n\n".join(blocks)


def review_markdown(record: dict, accidents: list[dict]) -> str:
    """Section du document de relecture pour une question : réponse puis accidents fournis."""
    lines = [
        f"## {record['id']} : {record['question']}",
        "",
        "### Réponse",
        "",
        record["text"],
        "",
        "### Accidents fournis au modèle",
        "",
    ]
    for accident in accidents:
        lines += ["```", format_accident(accident, max_words=10_000), "```", ""]
    return "\n".join(lines)
