# Recherche d'accidents industriels similaires (RAG sur la base ARIA)

[![Tests](https://github.com/birane-m/industrial-accident-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/birane-m/industrial-accident-rag/actions/workflows/tests.yml)

Avant une opération à risque, un ingénieur sécurité veut savoir si un accident similaire
s'est déjà produit, pourquoi, et ce qui aurait permis de l'éviter. Ce projet lui permet de
décrire une situation en français, avec ses propres mots, et retrouve les accidents passés
les plus proches dans la base ARIA, même quand ils n'emploient pas les mêmes termes. Un
modèle de langage résume ensuite leurs causes et les enseignements à retenir, en citant
chaque accident par son numéro ARIA pour que l'utilisateur puisse vérifier.

Tous les modèles tournent en local avec [Ollama](https://ollama.com), sans clé d'API.

## Données

La base ARIA (Analyse, Recherche et Information sur les Accidents) est tenue par le Bureau
d'Analyse des Risques et Pollutions Industriels (BARPI). Le projet utilise la consolidation
publiée sur data.gouv.fr :
[Analyse, Recherche et Information sur les Accidents ARIA](https://www.data.gouv.fr/datasets/analyse-recherche-et-information-sur-les-accidents),
sous [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/),
constituée à partir de la base officielle par
[lou-dupont/ARIA](https://github.com/lou-dupont/ARIA).

- 53 957 accidents, de 1794 à 2020, dont 88 % en France ;
- pour chaque accident, un récit en français (59 mots en médiane) et des métadonnées ;
- pour environ la moitié des accidents, les causes et les équipements en cause classés par
  les experts du BARPI.

Les données ne sont pas versionnées dans le dépôt : un script les télécharge et vérifie
leur intégrité.

## Installation

Le projet utilise [uv](https://docs.astral.sh/uv/) pour gérer l'environnement Python.

```bash
git clone https://github.com/birane-m/industrial-accident-rag.git
cd industrial-accident-rag
uv sync
```

## Préparation des données

```bash
uv run python scripts/download_data.py   # télécharge data/raw/aria.xlsx
uv run python scripts/prepare_data.py    # produit data/processed/accidents.parquet
```

Le nettoyage (`src/accident_rag/data.py`) normalise les récits, décompose l'échelle
européenne des accidents industriels en quatre indices, et découpe les colonnes à
plusieurs valeurs (causes, équipements, types d'événements) en listes de labels. Ce
découpage demande un peu de soin : certains labels contiennent eux-mêmes une virgule,
comme « Perte de confinement , étanchéité (sans rupture) ».

## Tests

```bash
uv run pytest
```

## Licence

Code sous licence MIT. Données sous Licence Ouverte 2.0 (Etalab).
