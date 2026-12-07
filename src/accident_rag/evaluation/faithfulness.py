"""Préparation de l'évaluation de la fidélité des réponses.

Une réponse est fidèle si chacune de ses affirmations se retrouve dans les accidents qu'elle
cite. Cette vérification est faite à la main : un humain compare chaque affirmation aux récits.
Ce module découpe les réponses en affirmations et prépare les documents de relecture.

Unité d'annotation : une puce de la réponse (une ligne commençant par « - »). Chaque puce
reçoit un verdict :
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
BULLET = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+(.*)")


def split_claims(text: str) -> list[dict]:
    """Découpe une réponse en affirmations (une par puce), avec leur partie et leurs citations.

    Une ligne de titre comme « **Causes récurrentes** : ... » ouvre une nouvelle partie ; si du
    texte suit le titre sur la même ligne, il compte comme une affirmation.
    """
    claims, section = [], ""
    for line in text.splitlines():
        heading = HEADING.match(line)
        if heading:
            section = heading.group(1).strip(" :")
            rest = line[heading.end() :].strip(" :")
            if rest:
                claims.append(_claim(section, rest))
            continue
        bullet = BULLET.match(line)
        if bullet and bullet.group(1).strip():
            claims.append(_claim(section, bullet.group(1).strip()))
    return claims


def _claim(section: str, text: str) -> dict:
    return {
        "partie": section,
        "affirmation": text,
        "citations": " ".join(str(n) for n in extract_citations(text)),
        "suggestion": section.lower().startswith(SUGGESTIONS_SECTION.lower()),
    }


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
