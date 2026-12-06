"""Pertinence d'un accident par rapport à un autre, calculée à partir des labels du BARPI.

Deux accidents sont d'autant plus similaires qu'ils partagent les mêmes causes premières, les
mêmes équipements et les mêmes types d'événements. Pour chaque colonne, on mesure le
recouvrement des deux ensembles de labels par l'indice de Jaccard :

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|    (1 : labels identiques, 0 : aucun label commun)

La pertinence est la moyenne des trois indices. Elle sert directement de gain dans le nDCG,
sans seuil : sur nos données, un seuil fixe donne des résultats très irréguliers (certains
accidents ont des centaines de « jumeaux », d'autres aucun).

Seuls les accidents dont les trois colonnes sont renseignées sont « jugeables » : pour les
autres, on ne sait pas dire s'ils sont pertinents.
"""

import numpy as np
import pandas as pd

RELEVANCE_COLUMNS = ("causes_premieres", "equipements", "type_evenement")


def jaccard(a: frozenset, b: frozenset) -> float:
    """Indice de Jaccard de deux ensembles (0 si les deux sont vides)."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


class LabelRelevance:
    """Calcule la pertinence entre accidents à partir de leurs labels."""

    def __init__(self, df: pd.DataFrame, columns: tuple[str, ...] = RELEVANCE_COLUMNS):
        self.columns = columns
        judged = df[df[list(columns)].apply(lambda row: all(len(v) > 0 for v in row), axis=1)]
        # Pour chaque accident jugeable : un ensemble de labels par colonne.
        self.labels: dict[int, tuple[frozenset, ...]] = {
            int(row.numero_aria): tuple(frozenset(getattr(row, c)) for c in columns)
            for row in judged.itertuples(index=False)
        }
        self._cache: dict[int, np.ndarray] = {}  # pertinences déjà calculées, par accident

    def is_judged(self, numero_aria: int) -> bool:
        """Vrai si l'on peut calculer la pertinence de cet accident."""
        return numero_aria in self.labels

    def gain(self, source: int, other: int) -> float:
        """Pertinence de `other` pour une question tirée de `source` (entre 0 et 1)."""
        a, b = self.labels[source], self.labels[other]
        return sum(jaccard(x, y) for x, y in zip(a, b, strict=True)) / len(a)

    def all_gains(self, source: int) -> np.ndarray:
        """Pertinence de chaque autre accident jugeable par rapport à `source`.

        Le calcul (environ 19 000 comparaisons) est gardé en mémoire : il resservira pour
        chaque méthode évaluée.
        """
        if source not in self._cache:
            others = (other for other in self.labels if other != source)
            self._cache[source] = np.array([self.gain(source, other) for other in others])
        return self._cache[source]

    def ideal_gains(self, source: int, k: int = 10) -> list[float]:
        """Les k meilleures pertinences possibles : le classement idéal pour le nDCG@k."""
        gains = self.all_gains(source)
        return sorted(gains, reverse=True)[:k]
