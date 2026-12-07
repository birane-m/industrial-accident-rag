"""Incertitude des résultats : intervalles de confiance et comparaisons appariées par bootstrap.

Avec 100 questions, une moyenne comme « rappel@10 = 0,80 » dépend des questions tirées : avec
100 autres questions, on aurait obtenu un autre chiffre. Le bootstrap estime cette variabilité
sans hypothèse sur la loi des données :
1. on tire 100 questions AVEC remise parmi les 100 (certaines reviennent, d'autres manquent) ;
2. on recalcule la moyenne ;
3. on répète 10 000 fois : l'intervalle qui contient 95 % de ces moyennes est l'intervalle de
   confiance à 95 %.

Pour comparer deux méthodes, on fait la même chose sur les DIFFÉRENCES question par question
(comparaison appariée) : chaque question sert de témoin à elle-même, ce qui est beaucoup plus
précis que de comparer deux intervalles séparés. Si l'intervalle de la différence ne contient
pas 0, l'écart est jugé réel.
"""

import numpy as np


def bootstrap_ci(
    values, n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Moyenne et intervalle de confiance bootstrap (méthode des percentiles).

    Renvoie (moyenne, borne basse, borne haute).
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_resamples, len(values)), replace=True).mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(samples, [alpha, 1 - alpha])
    return float(values.mean()), float(low), float(high)


def paired_difference(
    a, b, n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> dict[str, float]:
    """Compare deux méthodes évaluées sur les mêmes questions (a et b alignés par question).

    Renvoie l'écart moyen (a - b), son intervalle de confiance, et la part des tirages où
    l'écart change de signe : plus elle est petite, plus l'écart est fiable (elle joue un rôle
    proche de la moitié d'une p-valeur bilatérale).
    """
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean, low, high = bootstrap_ci(differences, n_resamples, level, seed)
    rng = np.random.default_rng(seed)
    samples = rng.choice(differences, size=(n_resamples, len(differences)), replace=True)
    sample_means = samples.mean(axis=1)
    opposite = np.mean(sample_means <= 0) if mean > 0 else np.mean(sample_means >= 0)
    return {
        "ecart": mean,
        "ic_bas": low,
        "ic_haut": high,
        "part_signe_oppose": float(opposite),
        "significatif": bool(low > 0 or high < 0),
    }
