"""Nettoie le fichier brut aria.xlsx et enregistre le tableau propre en Parquet.

Usage :
    uv run python scripts/prepare_data.py
"""

import sys

from accident_rag.config import load_config, project_path
from accident_rag.data import clean_dataframe, load_raw, save_processed


def main() -> int:
    config = load_config()["data"]
    raw_path = project_path(config["raw_path"])
    processed_path = project_path(config["processed_path"])

    if not raw_path.exists():
        print(f"Fichier introuvable : {raw_path}\nLancer d'abord scripts/download_data.py")
        return 1

    print(f"Lecture de {raw_path} (environ une minute)...")
    raw = load_raw(raw_path)
    df = clean_dataframe(raw)
    save_processed(df, processed_path)

    words = df["contenu"].str.split().map(len)
    print(f"{len(raw)} lignes lues, {len(df)} accidents conservés")
    print(f"Récits : {words.median():.0f} mots en médiane, {words.max()} au maximum")
    print(f"Causes premières renseignées : {(df['causes_premieres'].map(len) > 0).sum()} accidents")
    print(f"Tableau propre enregistré : {processed_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
