"""Tests de la tokenisation française."""

import pytest

from accident_rag.text import strip_accents, tokenize


def test_minuscules_et_mots_vides():
    assert tokenize("Une FUITE dans le réservoir", stem=False) == ["fuite", "reservoir"]


def test_apostrophes_et_lettres_isolees():
    assert tokenize("fuite d'ammoniac l'après-midi", stem=False) == ["fuite", "ammoniac", "midi"]


def test_nombres_supprimes():
    assert tokenize("571 m3 de kérosène en 1966", stem=False) == ["m3", "kerosene"]


def test_texte_vide():
    assert tokenize("", stem=False) == []
    assert tokenize("le la les", stem=False) == []


def test_strip_accents():
    assert strip_accents("dégagement éthylène îlot") == "degagement ethylene ilot"


def test_racinisation_regroupe_les_variantes():
    pytest.importorskip("Stemmer")
    assert tokenize("fuites") == tokenize("fuite")
    assert tokenize("incendies") == tokenize("incendie")
    assert tokenize("explosions") == tokenize("explosion")


def test_racinisation_insensible_aux_accents_de_la_requete():
    pytest.importorskip("Stemmer")
    # Les accents sont retirés après la racinisation, des deux côtés.
    assert tokenize("éthylène") == [strip_accents(t) for t in tokenize("éthylène")]
    assert all(t == strip_accents(t) for t in tokenize("dégagement d'éthylène"))
