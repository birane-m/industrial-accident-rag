"""Lecture de la configuration (config.yaml) et résolution des chemins."""

import os
from pathlib import Path

import yaml

# Racine du dépôt : src/accident_rag/config.py -> remonter de deux dossiers.
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    """Charge le fichier YAML de configuration et le renvoie sous forme de dictionnaire.

    La variable d'environnement OLLAMA_HOST, si elle existe, remplace l'adresse d'Ollama
    écrite dans le fichier (utile dans Docker, où Ollama tourne ailleurs que dans le conteneur).
    """
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if os.environ.get("OLLAMA_HOST"):
        config["embeddings"]["ollama_host"] = os.environ["OLLAMA_HOST"]
    return config


def project_path(relative: str) -> Path:
    """Transforme un chemin relatif de la configuration en chemin absolu."""
    return ROOT / relative
