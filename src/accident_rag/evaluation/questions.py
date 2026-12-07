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

# Version 2 de la consigne. La version 1 interdisait « les causes » de façon abstraite : sur
# 100 questions, 19 donnaient pourtant la cause de l'accident (« chariot non mis à la terre »,
# « quantité supérieure à la capacité prévue »...). La version 2 liste des interdits concrets,
# tirés de ces erreurs, et donne un exemple de bonne et de mauvaise description.
USER_PROMPT = """Voici le récit d'un accident industriel.

Récit : {narrative}

Écris la description qu'un ingénieur sécurité aurait pu taper AVANT cet accident, au moment de
préparer l'opération ou l'activité en cours, pour savoir si des accidents similaires se sont
déjà produits. Cet ingénieur ne sait pas ce qui va mal tourner : il connaît seulement
l'activité, l'installation et les produits.

Décris uniquement :
- l'activité ou l'opération (dépotage, maintenance, stockage, transport, mise en service...) ;
- l'installation ou l'équipement concerné ;
- la substance ou le matériau en jeu.

N'écris jamais :
- l'accident, ses conséquences ou sa cause ;
- un défaut, une anomalie, une négligence ou une non-conformité, par exemple « sans
  protection », « non mis à la terre », « mal positionné », « non conforme », « en mauvais
  état », « fissuré », « surchargé », « au-delà de la capacité » ;
- un scénario de risque précis, par exemple « risque d'hydrolyse si de l'eau entre en
  contact » ou « fuite possible entre le réacteur et la double enveloppe » ;
- une date, un lieu, un nom d'entreprise, un chiffre ou une quantité.

Emploie tes propres mots plutôt que ceux du récit. Une ou deux phrases, 15 à 35 mots, en
français.

Exemple, pour un récit où un flexible mal raccordé se désaccouple pendant le dépotage
d'ammoniac d'un camion-citerne, et où le nuage toxique entraîne l'évacuation de l'usine :
- bonne description : « Déchargement d'ammoniac liquide depuis un camion-citerne vers un
  réservoir de stockage d'usine, à l'aide d'un flexible de transfert. »
- mauvaise description : « Dépotage d'ammoniac avec un flexible mal raccordé, risque de nuage
  toxique et d'évacuation. » Elle donne la cause et les conséquences.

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
