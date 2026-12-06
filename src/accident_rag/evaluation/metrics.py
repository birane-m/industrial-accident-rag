"""Métriques de recherche d'information.

Deux familles de mesures :
- retrouver UN accident précis (l'accident d'origine d'une question) : rappel@k et rang réciproque ;
- classer correctement PLUSIEURS accidents plus ou moins pertinents : nDCG@k.
"""

import math
from collections.abc import Sequence


def reciprocal_rank(ranked_ids: Sequence[int], target: int) -> float:
    """1 / rang de `target` dans la liste (1 s'il est premier, 1/3 s'il est troisième...).

    Vaut 0 si `target` est absent. Sa moyenne sur toutes les questions est le MRR
    (Mean Reciprocal Rank) : il récompense le fait de placer le bon accident tout en haut.
    """
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id == target:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: Sequence[int], target: int, k: int) -> float:
    """1 si `target` est parmi les k premiers résultats, 0 sinon.

    Sa moyenne sur toutes les questions donne la part des questions pour lesquelles
    l'accident recherché apparaît dans les k premiers résultats.
    """
    return 1.0 if target in ranked_ids[:k] else 0.0


def dcg(gains: Sequence[float]) -> float:
    """Gain cumulé atténué (DCG) : un résultat pertinent compte d'autant moins qu'il est bas.

    Le gain du résultat de rang r est divisé par log2(r + 1) : le 1er compte entièrement,
    le 3e pour moitié, le 10e pour 29 %.
    """
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def ndcg(gains: Sequence[float], ideal_gains: Sequence[float]) -> float:
    """DCG normalisé, entre 0 et 1.

    gains : gains des résultats renvoyés, dans l'ordre du classement.
    ideal_gains : meilleurs gains possibles, triés par ordre décroissant (classement idéal).
    1 signifie que la méthode a renvoyé les accidents les plus pertinents, dans le bon ordre.
    """
    ideal = dcg(ideal_gains)
    return dcg(gains) / ideal if ideal > 0 else 0.0
