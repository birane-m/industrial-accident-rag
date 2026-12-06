"""Découpage d'un texte français en mots (tokenisation) pour la recherche par mots-clés."""

import functools
import re
import unicodedata

# Mots grammaticaux trop fréquents pour aider la recherche (« mots vides »).
# Liste volontairement courte : on n'y met aucun mot du vocabulaire des accidents.
STOPWORDS = frozenset(
    """
    a à afin ai aie aient ait alors après as au aucun aussi autre aux avaient avait avant
    avec avoir ayant c ça ce ceci cela celle celles celui cependant ces cet cette ceux chaque
    chez comme d dans de depuis des donc dont du durant e elle elles en encore entre est et
    étaient était été être eu eux fait faites font ici il ils j je l la laquelle le lequel les
    lesquels leur leurs lors lorsqu lorsque lui m ma mais me même mes moi mon n ne ni nos notre
    nous on ont or ou où par parce pas pendant peu peut plus pour pourquoi puis qu quand que
    quel quelle quelles quels qui quoi s sa sans se selon sera seront ses si sien sinon soit
    son sont sous sur t ta tandis te tel telle tes toi ton tous tout toute toutes très tu un
    une vers via vos votre vous y
    """.split()
)

WORD_PATTERN = re.compile(r"\w+")


@functools.cache
def _french_stemmer():
    """Racinisateur Snowball français (chargé une seule fois, au premier appel)."""
    import Stemmer  # PyStemmer : implémentation C de Snowball, très rapide

    return Stemmer.Stemmer("french")


def strip_accents(word: str) -> str:
    """Retire les accents : « dégagement » -> « degagement »."""
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def tokenize(text: str, stem: bool = True) -> list[str]:
    """Découpe un texte en mots normalisés.

    Étapes :
    1. minuscules et découpage en mots (« d'ammoniac » donne « d » et « ammoniac ») ;
    2. suppression des mots d'une lettre, des nombres et des mots vides ;
    3. racinisation (optionnelle) : « fuite », « fuites » et « fuité » donnent la même racine ;
    4. suppression des accents, pour qu'une requête tapée sans accents trouve quand même
       les bons documents. Elle vient après la racinisation, qui a besoin des accents.
    """
    words = [
        word
        for word in WORD_PATTERN.findall(text.lower())
        if len(word) > 1 and not word.isdigit() and word not in STOPWORDS
    ]
    if stem:
        words = _french_stemmer().stemWords(words)
    return [strip_accents(word) for word in words]
