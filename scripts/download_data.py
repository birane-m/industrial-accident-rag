"""Télécharge le fichier aria.xlsx depuis data.gouv.fr et vérifie son intégrité.

Usage :
    uv run python scripts/download_data.py

Si le fichier est déjà présent et intact, rien n'est retéléchargé.
"""

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from accident_rag.config import load_config, project_path


def sha256_of(path: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier, par blocs pour ne pas tout charger en mémoire."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    """Télécharge `url` vers `destination` (via un fichier temporaire, pour ne jamais
    laisser un fichier à moitié écrit en cas d'interruption)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Téléchargement de {url}")
    with urllib.request.urlopen(url) as response, open(temporary, "wb") as out:
        shutil.copyfileobj(response, out)
    temporary.replace(destination)


def main() -> int:
    config = load_config()["data"]
    destination = project_path(config["raw_path"])
    expected = config["sha256"]

    if destination.exists() and sha256_of(destination) == expected:
        print(f"Données déjà présentes et intactes : {destination}")
        return 0

    download(config["url"], destination)

    actual = sha256_of(destination)
    if actual != expected:
        print(
            "Attention : l'empreinte du fichier téléchargé ne correspond pas à celle attendue.\n"
            f"  attendue : {expected}\n  obtenue  : {actual}\n"
            "Le fichier a peut-être été mis à jour sur data.gouv.fr : les résultats "
            "d'évaluation risquent de ne plus être comparables.",
            file=sys.stderr,
        )
        return 1

    size_mb = destination.stat().st_size / 1e6
    print(f"Fichier enregistré : {destination} ({size_mb:.1f} Mo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
