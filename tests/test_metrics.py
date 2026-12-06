"""Tests des métriques de recherche, sur des exemples calculables à la main."""

import math

import pytest

from accident_rag.evaluation.metrics import dcg, ndcg, recall_at_k, reciprocal_rank


def test_rang_reciproque():
    assert reciprocal_rank([7, 3, 9], 7) == 1.0
    assert reciprocal_rank([7, 3, 9], 9) == pytest.approx(1 / 3)
    assert reciprocal_rank([7, 3, 9], 42) == 0.0
    assert reciprocal_rank([], 1) == 0.0


def test_rappel_at_k():
    assert recall_at_k([7, 3, 9], 9, k=3) == 1.0
    assert recall_at_k([7, 3, 9], 9, k=2) == 0.0


def test_dcg():
    # 1/log2(2) + 0.5/log2(3) + 0/log2(4)
    assert dcg([1.0, 0.5, 0.0]) == pytest.approx(1 + 0.5 / math.log2(3))
    assert dcg([]) == 0.0


def test_ndcg_classement_ideal():
    assert ndcg([0.9, 0.5, 0.1], [0.9, 0.5, 0.1]) == pytest.approx(1.0)


def test_ndcg_mauvais_ordre_penalise():
    assert ndcg([0.1, 0.5, 0.9], [0.9, 0.5, 0.1]) < 1.0


def test_ndcg_sans_pertinent_possible():
    assert ndcg([0.0, 0.0], [0.0, 0.0]) == 0.0
