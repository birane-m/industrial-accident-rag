"""Tests des intervalles de confiance et des comparaisons appariées."""

import numpy as np
import pytest

from accident_rag.evaluation.statistics import bootstrap_ci, paired_difference


def test_bootstrap_ci_contient_la_moyenne():
    values = np.random.default_rng(1).integers(0, 2, size=100)  # des 0 et des 1
    mean, low, high = bootstrap_ci(values)
    assert low <= mean <= high
    assert mean == pytest.approx(values.mean())


def test_bootstrap_ci_valeurs_constantes():
    assert bootstrap_ci([0.5] * 50) == pytest.approx((0.5, 0.5, 0.5))


def test_bootstrap_ci_largeur_attendue():
    # 100 questions, 80 % de succès : écart-type de la moyenne d'environ 0,04,
    # donc un intervalle à 95 % d'environ ±0,08.
    values = [1] * 80 + [0] * 20
    _, low, high = bootstrap_ci(values)
    assert 0.12 < high - low < 0.20


def test_bootstrap_reproductible():
    values = np.random.default_rng(2).random(30)
    assert bootstrap_ci(values, seed=3) == bootstrap_ci(values, seed=3)


def test_difference_nette_significative():
    a = [1.0] * 60 + [0.0] * 40
    b = [0.0] * 100
    result = paired_difference(a, b)
    assert result["ecart"] == pytest.approx(0.6)
    assert result["significatif"]
    assert result["part_signe_oppose"] == 0.0


def test_difference_aleatoire_non_significative():
    # Deux méthodes équivalentes : chacune gagne sur des questions différentes, au hasard.
    rng = np.random.default_rng(4)
    a = rng.integers(0, 2, size=100)
    b = rng.permutation(a)
    assert not paired_difference(a, b)["significatif"]
