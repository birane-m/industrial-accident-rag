"""Évaluation d'une méthode de recherche sur le jeu de questions.

Pour chaque question (générée à partir d'un accident « d'origine »), on mesure :
- si la méthode retrouve l'accident d'origine : rang réciproque, rappel@1, @5, @10 ;
- si les 10 premiers résultats sont des accidents similaires : nDCG@10 et recouvrement moyen
  des labels, calculés sur la liste « condensée ».

Liste condensée : on retire du classement l'accident d'origine (déjà mesuré à part) et les
accidents non jugeables (labels incomplets), puis on garde les 10 premiers. Sans cela, une
méthode serait pénalisée pour avoir renvoyé un accident peut-être très pertinent, mais dont
on ignore les labels. C'est une pratique classique quand les jugements sont incomplets.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from accident_rag.evaluation.metrics import ndcg, recall_at_k, reciprocal_rank
from accident_rag.evaluation.relevance import LabelRelevance
from accident_rag.retrieval.base import Retriever


def evaluate_question(
    ranked_ids: Sequence[int], source: int, relevance: LabelRelevance, k: int = 10
) -> dict:
    """Mesures pour une question, à partir du classement renvoyé par une méthode."""
    condensed = [i for i in ranked_ids if i != source and relevance.is_judged(i)][:k]
    gains = [relevance.gain(source, i) for i in condensed]
    return {
        "rang_reciproque": reciprocal_rank(ranked_ids, source),
        "rappel@1": recall_at_k(ranked_ids, source, 1),
        "rappel@5": recall_at_k(ranked_ids, source, 5),
        "rappel@10": recall_at_k(ranked_ids, source, 10),
        f"ndcg@{k}": ndcg(gains, relevance.ideal_gains(source, k)),
        f"recouvrement@{k}": float(np.mean(gains)) if gains else 0.0,
    }


def evaluate_retriever(
    retriever: Retriever,
    questions: pd.DataFrame,
    relevance: LabelRelevance,
    depth: int = 100,
    k: int = 10,
) -> pd.DataFrame:
    """Évalue une méthode sur toutes les questions ; renvoie une ligne de mesures par question.

    questions : colonnes `id`, `source` (numéro ARIA d'origine) et `question`.
    depth : nombre de résultats demandés à la méthode (la liste condensée est prise dedans).
    """
    rows = []
    for question in questions.itertuples(index=False):
        hits = retriever.search(question.question, k=depth)
        ranked = [hit.numero_aria for hit in hits]
        measures = evaluate_question(ranked, int(question.source), relevance, k=k)
        rows.append({"id": question.id, "source": question.source, **measures})
    return pd.DataFrame(rows)


def random_baseline(questions: pd.DataFrame, relevance: LabelRelevance) -> float:
    """Recouvrement moyen des labels avec un accident tiré au hasard : le niveau « zéro »."""
    return float(np.mean([relevance.all_gains(int(s)).mean() for s in questions["source"]]))
