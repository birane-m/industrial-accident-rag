"""Lecture de la configuration (config.yaml) et résolution des chemins."""

from pathlib import Path

import yaml

# Racine du dépôt : src/accident_rag/config.py -> remonter de deux dossiers.
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    """Charge le fichier YAML de configuration et le renvoie sous forme de dictionnaire."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative: str) -> Path:
    """Transforme un chemin relatif de la configuration en chemin absolu."""
    return ROOT / relative
