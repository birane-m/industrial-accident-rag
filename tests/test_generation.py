"""Tests de la génération : contexte, citations, appel au modèle (avec un faux client)."""

from types import SimpleNamespace

from accident_rag.generation import (
    OllamaGenerator,
    build_messages,
    check_citations,
    extract_citations,
    format_accident,
)

ACCIDENT = {
    "numero_aria": 32660,
    "titre": "Fuite d'ammoniac sur un camion-citerne",
    "date": "12/03/2006",
    "contenu": "Lors du dépotage, un flexible se désaccouple.",
    "causes_premieres": ["Défauts matériels", "Rupture"],
    "equipements": [],
}


def test_format_accident():
    text = format_accident(ACCIDENT)
    assert text.startswith("[ARIA 32660] Fuite d'ammoniac sur un camion-citerne (12/03/2006)")
    assert "Causes premières (BARPI) : Défauts matériels ; Rupture" in text
    assert "Équipements" not in text  # liste vide : ligne omise
    assert "Récit : Lors du dépotage" in text


def test_format_accident_tronque_les_recits_longs():
    long_accident = {**ACCIDENT, "contenu": " ".join(["mot"] * 50)}
    assert format_accident(long_accident, max_words=10).endswith("mot [...]")


def test_build_messages():
    messages = build_messages("dépotage d'ammoniac", [ACCIDENT])
    assert messages[0]["role"] == "system" and "[ARIA 12345]" in messages[0]["content"]
    assert "Situation : dépotage d'ammoniac" in messages[1]["content"]
    assert "[ARIA 32660]" in messages[1]["content"]


def test_extract_citations():
    text = "Fuite [ARIA 32660]. Voir aussi ARIA n° 26977 et [aria 32660]."
    assert extract_citations(text) == [32660, 26977]
    assert extract_citations("Aucune source.") == []


def test_check_citations():
    valid, invalid = check_citations("[ARIA 1] et [ARIA 99]", allowed=[1, 2, 3])
    assert valid == [1] and invalid == [99]


class FakeChatClient:
    """Imite ollama.Client.chat, avec ou sans affichage progressif."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def chat(self, stream=False, **kwargs):
        self.calls.append({"stream": stream, **kwargs})
        if not stream:
            return SimpleNamespace(message=SimpleNamespace(content=self.answer))
        words = self.answer.split(" ")
        pieces = [w + " " for w in words[:-1]] + [words[-1]]
        return (SimpleNamespace(message=SimpleNamespace(content=p)) for p in pieces)


def test_generate_reglages():
    client = FakeChatClient("Réponse [ARIA 1].")
    generator = OllamaGenerator("qwen3:4b-instruct", num_ctx=8192, client=client)
    assert generator.generate([{"role": "user", "content": "q"}]) == "Réponse [ARIA 1]."
    call = client.calls[0]
    assert call["think"] is False
    assert call["options"]["num_ctx"] == 8192


def test_generate_progressif():
    received = []
    generator = OllamaGenerator("m", client=FakeChatClient("Une réponse en plusieurs morceaux"))
    text = generator.generate([], on_token=received.append)
    assert text == "Une réponse en plusieurs morceaux"
    assert len(received) == 5 and "".join(received) == text
