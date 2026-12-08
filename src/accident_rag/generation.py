"""Génération de la réponse : un modèle de langage résume les accidents retrouvés.

Le modèle reçoit la situation décrite par l'utilisateur et les accidents retrouvés par la
recherche. Il doit répondre UNIQUEMENT à partir de ces accidents et citer chacun sous la
forme [ARIA 12345]. Deux garde-fous sont assurés par le code, pas par le modèle :
- la liste des sources et leurs liens sont construits à partir des données (jamais inventés) ;
- chaque numéro cité est vérifié : un numéro absent des accidents fournis est une citation
  inventée, signalée automatiquement.
"""

import re
from collections.abc import Callable, Iterator, Sequence

# Historique de la consigne :
# - v1 : le modèle présentait des bonnes pratiques générales comme si elles venaient des
#   accidents cités (« vérifier la corrosion avant chaque dépotage [ARIA 12683] », alors que le
#   récit n'en dit rien) ;
# - v2 : séparation entre ce que disent les récits (cité) et ce que le modèle en déduit (non
#   cité, présenté comme une piste). Fidèle, mais le modèle recopiait les récits au lieu de les
#   résumer, et la réponse doublait de longueur (240 s de génération au lieu de 130) ;
# - v3 : mêmes règles de fidélité, avec des contraintes de longueur pour obtenir une synthèse.
SYSTEM_PROMPT = """Tu es un assistant de retour d'expérience pour des ingénieurs sécurité de \
l'industrie. On te donne une situation décrite par un ingénieur et des accidents passés \
extraits de la base ARIA du BARPI.

Règles :
- Appuie-toi UNIQUEMENT sur les accidents fournis. N'ajoute aucun fait, chiffre, date ou \
cause qui n'y figure pas.
- Après chaque affirmation tirée d'un accident, cite-le sous la forme [ARIA 12345].
- N'attribue à un accident que ce que son récit ou ses labels disent vraiment. Par exemple, \
n'écris pas « lors du dépotage » si le récit ne le précise pas.
- Si un accident fourni n'a pas de rapport avec la situation, ne l'utilise pas.
- Si aucun accident n'est pertinent, dis-le simplement.
- Réponds en français, de façon concise et factuelle. La réponse complète ne doit pas \
dépasser 350 mots.

Structure de la réponse :
**Accidents similaires** : une phrase courte par accident pertinent (25 mots au plus) : ce \
qui s'est passé, avec sa source. Résume les récits, ne les recopie pas.
**Causes récurrentes** : les causes qui reviennent d'un accident à l'autre, avec leurs sources.
**Enseignements tirés des récits** : trois à cinq points. Uniquement des mesures, constats ou \
défaillances explicitement écrits dans les récits et utiles pour prévenir un accident \
semblable, avec leur source. Si les récits n'en mentionnent aucun, écris « Les récits ne \
mentionnent pas d'enseignement explicite. »
**Pistes complémentaires** : deux ou trois mesures de prévention que tu proposes toi-même à \
partir de ces accidents. Elles ne figurent pas dans les récits : ne mets aucune citation."""

USER_PROMPT = """Situation : {question}

Accidents trouvés dans la base ARIA :

{context}"""

CITATION_PATTERN = re.compile(r"ARIA\s*(?:n°\s*)?(\d+)", re.IGNORECASE)


def _truncate(text: str, max_words: int) -> str:
    """Coupe un texte trop long (les récits très longs sont rares : 854 mots au maximum)."""
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " [...]"


def format_accident(accident: dict, max_words: int = 600) -> str:
    """Met en forme un accident pour le contexte du modèle.

    accident : dictionnaire avec numero_aria, titre, date (texte), contenu, et éventuellement
    causes_premieres et equipements (listes de labels classés par le BARPI).
    """
    lines = [f"[ARIA {accident['numero_aria']}] {accident['titre']} ({accident['date']})"]
    if accident.get("causes_premieres"):
        lines.append("Causes premières (BARPI) : " + " ; ".join(accident["causes_premieres"]))
    if accident.get("equipements"):
        lines.append("Équipements (BARPI) : " + " ; ".join(accident["equipements"]))
    lines.append("Récit : " + _truncate(accident["contenu"], max_words))
    return "\n".join(lines)


def build_messages(question: str, accidents: Sequence[dict]) -> list[dict]:
    """Construit la conversation envoyée au modèle : consigne, puis situation et accidents."""
    context = "\n\n".join(format_accident(accident) for accident in accidents)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT.format(question=question, context=context)},
    ]


def extract_citations(text: str) -> list[int]:
    """Numéros ARIA cités dans un texte, dans l'ordre d'apparition et sans doublon."""
    return list(dict.fromkeys(int(number) for number in CITATION_PATTERN.findall(text)))


def check_citations(text: str, allowed: Sequence[int]) -> tuple[list[int], list[int]]:
    """Sépare les citations valides (accidents fournis) des citations inventées."""
    cited = extract_citations(text)
    allowed_set = set(allowed)
    return [n for n in cited if n in allowed_set], [n for n in cited if n not in allowed_set]


class OllamaGenerator:
    """Modèle de langage servi localement par Ollama."""

    def __init__(
        self,
        model: str,
        host: str | None = None,
        temperature: float = 0.2,
        num_ctx: int = 8192,
        timeout: float = 600,
        client=None,
    ):
        """
        num_ctx : taille de la fenêtre de contexte, en tokens. Par défaut, Ollama s'arrête à
            4 096 tokens et tronque le début du texte sans avertir : 5 récits longs et la
            consigne pourraient dépasser cette limite.
        """
        self.model = model
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        if client is None:
            import ollama  # importé ici : les tests peuvent fournir un faux client

            client = ollama.Client(host=host, timeout=timeout)
        self.client = client

    def _request(self, messages: list[dict]) -> dict:
        """Paramètres communs des appels au modèle (sans mode « réflexion »)."""
        return {
            "model": self.model,
            "messages": messages,
            "options": self.options,
            "think": False,
            "keep_alive": "10m",
        }

    def stream(self, messages: list[dict]) -> Iterator[str]:
        """Produit la réponse morceau par morceau, dès que le modèle les écrit."""
        for chunk in self.client.chat(**self._request(messages), stream=True):
            yield chunk.message.content

    def generate(self, messages: list[dict], on_token: Callable[[str], None] | None = None) -> str:
        """Génère la réponse complète.

        on_token : si fourni, chaque morceau est transmis à cette fonction dès son arrivée
        (pour l'afficher au fur et à mesure).
        """
        if on_token is None:
            return self.client.chat(**self._request(messages)).message.content
        pieces = []
        for piece in self.stream(messages):
            pieces.append(piece)
            on_token(piece)
        return "".join(pieces)
