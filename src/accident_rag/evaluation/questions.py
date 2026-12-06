"""Construction des questions de test à partir d'accidents réels.

Principe : on tire au hasard des accidents « d'origine », et pour chacun, un modèle de langage
rédige la situation de travail qui a précédé l'accident, telle qu'un ingénieur sécurité la
décrirait AVANT l'opération pour chercher des accidents similaires. On sait ainsi qu'au moins
un accident est pertinent pour chaque question : celui d'origine.

Risque connu : le modèle peut reprendre les mots exacts du récit, ce qui avantagerait la
recherche par mots-clés. La consigne l'interdit, et `word_overlap` mesure ce recouvrement
pour le vérifier.
"""

import random
import re

import pandas as pd

from accident_rag.evaluation.relevance import RELEVANCE_COLUMNS
from accident_rag.text import tokenize

SYSTEM_PROMPT = (
    "Tu aides à construire un jeu de test pour un moteur de recherche d'accidents industriels."
)

USER_PROMPT = """Voici le récit d'un accident industriel.

Récit : {narrative}

Écris la description qu'un ingénieur sécurité aurait pu taper AVANT cet accident, au moment de
préparer l'opération ou l'activité en cours, pour savoir si des accidents similaires se sont
déjà produits.

Règles :
- décris la situation de travail : l'activité ou l'opération, l'installation ou l'équipement,
  la substance en jeu ;
- ne raconte pas l'accident : ni ce qui s'est passé, ni ses conséquences, ni ses causes ;
- pas de date, de lieu, de nom d'entreprise ni de numéro ;
- emploie tes propres mots plutôt que ceux du récit, comme quelqu'un qui ne l'a pas lu ;
- une ou deux phrases, 15 à 35 mots, en français.

Réponds uniquement par la description, sans guillemets ni introduction."""


def select_sources(df: pd.DataFrame, n: int, seed: int = 42, min_words: int = 30) -> list[int]:
    """Tire au hasard n accidents d'origine, de façon reproductible.

    Conditions : les trois colonnes de labels sont renseignées (pour calculer la pertinence)
    et le récit compte au moins `min_words` mots (assez de matière pour une question).
    """
    labelled = df[list(RELEVANCE_COLUMNS)].apply(lambda row: all(len(v) > 0 for v in row), axis=1)
    long_enough = df["contenu"].str.split().map(len) >= min_words
    candidates = sorted(df.loc[labelled & long_enough, "numero_aria"].astype(int))
    return sorted(random.Random(seed).sample(candidates, n))


def clean_question(text: str) -> str:
    """Nettoie la réponse du modèle : une seule ligne, sans guillemets ni préfixe."""
    quotes = " \"'«»“”"
    text = " ".join(text.split()).strip(quotes)
    text = re.sub(r"^(description|question)\s*:\s*", "", text, flags=re.IGNORECASE)
    return text.strip(quotes)


def generate_question(client, model: str, narrative: str, seed: int = 42) -> str:
    """Demande au modèle de rédiger la question correspondant à un récit.

    La température basse et la graine fixe rendent la génération (presque) reproductible.
    think=False désactive le mode « réflexion » de Qwen3, inutile ici et très lent sur
    processeur.
    """
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(narrative=narrative)},
        ],
        think=False,
        options={"temperature": 0.2, "seed": seed},
        keep_alive="10m",
    )
    return clean_question(response.message.content)


def word_overlap(question: str, narrative: str) -> float:
    """Part des mots de la question (après racinisation) qui figurent aussi dans le récit.

    Proche de 1 : la question recopie le vocabulaire du récit, ce qui facilite la tâche de
    BM25. Proche de 0 : la question est formulée avec d'autres mots.
    """
    question_words = set(tokenize(question))
    if not question_words:
        return 0.0
    return len(question_words & set(tokenize(narrative))) / len(question_words)
