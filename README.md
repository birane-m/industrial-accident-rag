# Recherche d'accidents industriels similaires (RAG sur la base ARIA)

[![Tests](https://github.com/birane-m/industrial-accident-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/birane-m/industrial-accident-rag/actions/workflows/tests.yml)

Avant une opération à risque, un ingénieur sécurité veut savoir si un accident similaire
s'est déjà produit, pourquoi, et ce qui aurait permis de l'éviter. Ce projet lui permet de
décrire une situation en français, avec ses propres mots, et retrouve les accidents passés
les plus proches dans la base ARIA, même quand ils n'emploient pas les mêmes termes. Un
modèle de langage résume ensuite leurs causes et les enseignements à retenir, en citant
chaque accident par son numéro ARIA pour que l'utilisateur puisse vérifier.

Tous les modèles tournent en local avec [Ollama](https://ollama.com), sans clé d'API ni
carte graphique.

## En bref

- **Recherche hybride** : BM25 (mots-clés, racinisation française) et embeddings bge-m3
  (sens), fusionnés par Reciprocal Rank Fusion.
- **Réponse sourcée** : qwen3:4b-instruct rédige à partir des 5 accidents retrouvés, et le
  code vérifie que chaque citation `[ARIA n]` renvoie bien à un accident fourni.
- **Évaluation chiffrée** : 4 méthodes de recherche comparées sur 100 questions, avec
  intervalles de confiance, et fidélité des réponses mesurée affirmation par affirmation.
- **Mise en service** : API FastAPI avec réponse en flux, image Docker, tests Pytest
  exécutés à chaque push.

## Exemple

Question : « Explosion dans un silo à grains pendant le nettoyage »

```text
**Accidents similaires** :
Une explosion dans un silo à grains cause des blessures graves et des dégâts
structurels [ARIA 25083].
...
**Enseignements tirés des récits** :
Les opérations de nettoyage doivent être effectuées avec précaution pour éviter
l'accumulation de poussières [ARIA 25083].
...
Sources : 25083, 29708, 12261, 15779, 12260 (5 citées, aucune citation inventée)
Recherche : 0,1 s ; rédaction : 91 s (processeur seul)
```

Chaque numéro renvoie à la fiche officielle de l'accident sur le site ARIA.

## Fonctionnement

```mermaid
flowchart TB
    subgraph prep["Préparation, une seule fois"]
        xlsx[("aria.xlsx<br/>data.gouv.fr")] --> clean["Nettoyage<br/>53 957 récits"]
        clean --> bm25idx[("Index BM25")]
        clean --> emb["Embeddings bge-m3<br/>(Ollama)"] --> faiss[("Index FAISS")]
    end

    subgraph ask["Réponse à une question"]
        api["API FastAPI<br/>/search · /ask"] --> q(["Question en français"])
        q --> s1["Recherche BM25<br/>mots-clés"]
        q --> s2["Recherche bge-m3<br/>sens"]
        s1 --> rrf["Fusion RRF"]
        s2 --> rrf
        rrf --> top["5 accidents<br/>les plus proches"]
        top --> llm["qwen3:4b-instruct<br/>(Ollama)"]
        llm --> check{"Contrôle<br/>des citations"}
        check --> out(["Réponse sourcée<br/>[ARIA n] + liens"])
    end

    bm25idx -.-> s1
    faiss -.-> s2
```

1. **Recherche par mots-clés** (`retrieval/bm25.py`) : BM25 avec racinisation Snowball
   française, accents retirés, mots vides supprimés.
2. **Recherche par le sens** (`retrieval/dense.py`) : les 53 957 récits sont transformés en
   vecteurs par bge-m3 (calcul d'environ une nuit sur processeur, reprenable après
   interruption), puis indexés avec FAISS. La question est comparée à tous les récits par
   similarité cosinus.
3. **Fusion** (`retrieval/hybrid.py`) : chaque accident reçoit la somme de 1 / (60 + rang)
   sur les deux listes. La fusion ne dépend que des rangs, donc pas de l'échelle des scores.
4. **Génération** (`generation.py`) : la consigne impose trois parties appuyées sur les
   récits (accidents similaires, causes récurrentes, enseignements), avec une citation par
   phrase et une longueur bornée, puis des pistes complémentaires présentées comme des
   suggestions du modèle. Le mode
   « réflexion » du modèle est désactivé.
5. **Contrôle** (`pipeline.py`) : les numéros cités sont extraits de la réponse et comparés
   à ceux des accidents fournis ; un numéro absent est signalé comme inventé.

## Résultats

### Recherche

Il n'existe pas de questions de référence pour ARIA : le jeu de test a été construit.
Pour 100 accidents tirés au hasard (récit d'au moins 30 mots), qwen3:4b-instruct décrit la
situation de départ sans révéler ce qui s'est passé ni pourquoi. Une méthode réussit si
elle retrouve l'accident d'origine. Comme d'autres accidents peuvent aussi être pertinents,
le **recouvrement** mesure en plus la ressemblance des 10 premiers résultats avec l'accident
d'origine : moyenne des indices de Jaccard sur les causes, les équipements et les types
d'événements classés par le BARPI.

| Méthode          | MRR   | Rappel@1 | Rappel@10 | nDCG@10 | Recouvrement@10 |
|------------------|-------|----------|-----------|---------|-----------------|
| BM25             | **0,688** | **0,61** | **0,80** | 0,475 | 0,414 |
| Hybride (RRF)    | 0,634 | 0,56 | **0,80** | **0,485** | **0,428** |
| bge-m3           | 0,482 | 0,39 | 0,65 | 0,470 | 0,417 |
| qwen3-embedding  | 0,348 | 0,26 | 0,51 | 0,445 | 0,391 |
| Hasard           |       |      |      |       | 0,222 |

Intervalles de confiance à 95 % par bootstrap (10 000 tirages), comparaisons appariées avec
BM25 :

- **BM25 retrouve le mieux l'accident d'origine.** Les questions générées reprennent
  souvent des mots du récit, ce qui avantage la recherche par mots-clés. Même quand la
  question reprend peu de mots (moins de 55 %), BM25 reste devant bge-m3 (MRR 0,48 contre
  0,25) : l'idée que les embeddings compensent dans ce cas n'est pas confirmée.
- **L'hybride donne les résultats les plus pertinents dans l'ensemble** : recouvrement
  +0,014 [+0,001 ; +0,027] par rapport à BM25, pour un MRR un peu plus faible
  (−0,054 [−0,105 ; −0,004]). C'est la méthode retenue pour l'outil : elle retrouve aussi
  des accidents décrits avec d'autres mots, ce qu'un utilisateur réel fera plus souvent que
  le générateur de questions.
- **bge-m3 devance nettement qwen3-embedding** sur toutes les mesures.
- Le classement est le même avec une première version des questions, qui laissait
  parfois deviner la cause : le résultat ne dépend pas de ce choix.

### Fidélité des réponses

30 réponses tirées au hasard ont été découpées en 252 affirmations, chacune comparée aux
récits qu'elle cite (les « pistes complémentaires », présentées comme des suggestions du
modèle et sans citation, ne sont pas comptées) : **S** (soutenue par le récit), **P** (partiellement soutenue :
exacte sur le fond mais avec un détail ajouté ou généralisé), **N** (non soutenue).
L'annotation a été faite en deux passes puis contrôlée par sondage.

| Partie de la réponse    | S    | P    | N    |
|-------------------------|------|------|------|
| Accidents similaires    | 89 % | 11 % | 0 %  |
| Causes récurrentes      | 74 % | 24 % | 2 %  |
| Enseignements           | 48 % | 41 % | 11 % |
| **Ensemble**            | **66 %** | **28 %** | **6 %** |

- Aucune citation inventée sur les 30 réponses.
- 30 % des réponses contiennent au moins une affirmation non soutenue.
- Le modèle résume fidèlement les faits, mais tend à généraliser quand il formule des
  enseignements : c'est la partie à relire avec le plus d'attention.

Temps de réponse médian : 77 s sur un ordinateur portable sans carte graphique (16 Go de
RAM), dont 0,1 s de recherche.

## Limites

- Les questions de test sont générées par un modèle : elles sont plus proches des récits
  que les questions d'un vrai utilisateur, et favorisent la recherche par mots-clés.
- Le recouvrement ne porte que sur les accidents dont les causes ont été classées par le
  BARPI, soit environ la moitié de la base.
- La fidélité est mesurée sur 30 réponses : les pourcentages donnent un ordre de grandeur.
- Un modèle de 4 milliards de paramètres sur processeur est lent (plus d'une minute par
  réponse) et généralise parfois au-delà des récits. Les citations vérifiables permettent
  à l'utilisateur de contrôler chaque affirmation.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/) et [Ollama](https://ollama.com).

```bash
git clone https://github.com/birane-m/industrial-accident-rag.git
cd industrial-accident-rag
uv sync
ollama pull bge-m3
ollama pull qwen3:4b-instruct
```

## Construction des données et des index

```bash
uv run python scripts/download_data.py      # télécharge data/raw/aria.xlsx et vérifie son empreinte
uv run python scripts/prepare_data.py       # nettoie et produit data/processed/accidents.parquet
uv run python scripts/build_index.py        # index BM25 (quelques secondes)
uv run python scripts/build_embeddings.py   # embeddings bge-m3 (plusieurs heures, reprenable)
```

## Utilisation

En ligne de commande :

```bash
uv run python scripts/ask.py "dépotage d'ammoniac depuis un camion-citerne"
```

Avec l'API :

```bash
uv run uvicorn accident_rag.api.main:app --port 8000
```

| Route          | Rôle |
|----------------|------|
| `GET /health`  | état du service : nombre d'accidents chargés, Ollama joignable |
| `POST /search` | recherche seule, environ 0,1 s |
| `POST /ask`    | réponse complète, envoyée au fil de sa rédaction (NDJSON) ou en un bloc avec `"stream": false` |

```bash
curl -N -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "Explosion dans un silo à grains pendant le nettoyage"}'
```

La documentation interactive est servie sur http://localhost:8000/docs.

Avec Docker (Ollama lancé sur la machine, données et index construits dans `data/`) :

```bash
docker compose up --build
```

## Reproduire l'évaluation

```bash
uv run python scripts/build_eval_set.py              # 100 questions (eval/questions.jsonl)
uv run python scripts/evaluate.py                    # mesures par méthode (resultats/)
uv run python scripts/analyze_results.py             # intervalles de confiance et comparaisons
uv run python scripts/build_faithfulness_review.py   # 30 réponses et grille d'annotation
uv run python scripts/faithfulness_summary.py        # synthèse de la grille annotée
```

Les questions, les réponses annotées et les résultats sont versionnés dans `eval/` et
`resultats/`. Tous les réglages (modèles, k, graines aléatoires) sont dans `config.yaml`.

## Organisation du dépôt

```text
config.yaml              réglages du projet
src/accident_rag/
  data.py                nettoyage des données ARIA
  text.py                découpage en mots, racinisation
  embeddings.py          appels au modèle d'embeddings (Ollama)
  retrieval/             BM25, recherche dense (FAISS), fusion hybride
  generation.py          consigne et appels au modèle de langage
  pipeline.py            recherche, génération et contrôle des citations
  evaluation/            mesures, pertinence par les labels, statistiques, fidélité
  api/                   API FastAPI
scripts/                 points d'entrée en ligne de commande
tests/                   tests Pytest (sans Ollama ni données)
eval/, resultats/        jeu de test, annotations et résultats
notebooks/               exploration des données
docs/rapport/            rapport du projet (LaTeX)
```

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

## Tests

```bash
uv run pytest
```

Les tests utilisent de faux modèles et de petites données : ils tournent en une seconde,
sans Ollama, et sont exécutés par GitHub Actions à chaque push.

## Licence

Code sous licence MIT. Données sous Licence Ouverte 2.0 (Etalab).
