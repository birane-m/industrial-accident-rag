"""Chargement et nettoyage des accidents de la base ARIA.

Le fichier brut (aria.xlsx) contient une ligne par accident et 19 colonnes. Ce module :
- renomme les colonnes en noms courts, sans accents ni espaces ;
- nettoie le récit de l'accident (colonne Contenu) ;
- découpe les colonnes à plusieurs valeurs (causes, équipements, ...) en listes de labels ;
- décompose l'échelle européenne des accidents industriels en quatre indices numériques.
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

# Noms des colonnes du fichier brut -> noms utilisés dans le projet.
COLUMNS = {
    "Numéro ARIA": "numero_aria",
    "Titre": "titre",
    "Type de publication": "type_publication",
    "Date": "date",
    "Code NAF": "code_naf",
    "Pays": "pays",
    "Département": "departement",
    "Commune": "commune",
    "Type d'accident": "type_accident",
    "Type évènement": "type_evenement",
    "Matière": "matieres",
    "Equipements": "equipements",
    "Classe de danger CLP": "classe_danger_clp",
    "Causes profondes": "causes_profondes",
    "Causes premières": "causes_premieres",
    "Conséquences": "consequences",
    "Echelle": "echelle",
    "Adresse web": "url",
    "Contenu": "contenu",
}

# Colonnes à plusieurs labels, découpées en listes par split_labels.
# La colonne Classe de danger CLP n'en fait pas partie : certains de ses labels
# contiennent une virgule suivie d'un espace (« Corrosion, irritation cutanée »),
# ce qui rend tout découpage automatique ambigu. Elle reste en texte brut.
LABEL_COLUMNS = [
    "type_accident",
    "type_evenement",
    "equipements",
    "causes_profondes",
    "causes_premieres",
    "consequences",
]

# Échelle européenne des accidents industriels : quatre indices de 0 à 6.
# Exemple de valeur brute : « 5H, 0En, 0Ec, 6M ».
ECHELLE_PATTERN = re.compile(r"(\d)H,\s*(\d)En,\s*(\d)Ec,\s*(\d)M")
ECHELLE_COLUMNS = [
    "echelle_humain",  # conséquences humaines et sociales (H)
    "echelle_environnement",  # conséquences environnementales (En)
    "echelle_economique",  # conséquences économiques (Ec)
    "echelle_matieres",  # matières dangereuses relâchées (M)
]


def clean_text(text: str) -> str:
    """Nettoie un récit d'accident.

    - normalise l'Unicode (forme NFC) pour que « é » soit toujours le même caractère ;
    - remplace les espaces insécables par des espaces simples ;
    - supprime les espaces et sauts de ligne au début et à la fin ;
    - fusionne les espaces multiples, et les lignes vides successives en un seul saut de ligne.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\xa0", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def split_labels(value) -> list[str]:
    """Découpe une cellule à plusieurs labels en liste.

    Le séparateur est la virgule, mais trois pièges empêchent un simple value.split(","):
    - certains labels contiennent une virgule précédée d'un espace :
      « Perte de confinement , étanchéité (sans rupture) » est UN seul label ;
    - certains labels contiennent des virgules entre parenthèses :
      « Traitement mécanique (tour, fraise, laminoir) » est UN seul label ;
    - le séparateur est tantôt « , » tantôt « , » sans espace après.

    Règle retenue : on coupe sur une virgule qui n'est ni précédée d'un espace,
    ni située entre parenthèses ou crochets. Les doublons sont retirés, l'ordre est conservé.
    """
    if not isinstance(value, str) or not value.strip():
        return []

    labels, current, depth = [], [], 0
    for i, char in enumerate(value):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(0, depth - 1)

        is_separator = char == "," and depth == 0 and (i == 0 or value[i - 1] != " ")
        if is_separator:
            labels.append("".join(current))
            current = []
        else:
            current.append(char)
    labels.append("".join(current))

    # Espaces normalisés, virgules orphelines retirées aux extrémités.
    cleaned = (" ".join(label.split()).strip(" ,") for label in labels)
    return list(dict.fromkeys(label for label in cleaned if label))


def split_matieres(value) -> list[str]:
    """Découpe la colonne Matière en liste de substances.

    Chaque substance commence par un code entre crochets (numéro CAS ou code interne) :
    « [7664-41-7] AMMONIAC,[74-98-6] PROPANE ». Les noms eux-mêmes peuvent contenir
    des virgules (« [121-69-7] N,N-DIMETHYLANILINE »), on coupe donc seulement sur
    une virgule suivie d'un crochet ouvrant.
    """
    if not isinstance(value, str) or not value.strip():
        return []
    # strip(" ,") retire les virgules orphelines de quelques cellules (« ,,,[A-C016] ... »).
    parts = (" ".join(part.split()).strip(" ,") for part in re.split(r",\s*(?=\[)", value))
    return list(dict.fromkeys(part for part in parts if part))


def parse_echelle(value) -> list[int | None]:
    """Renvoie les quatre indices de l'échelle européenne [H, En, Ec, M], ou des None."""
    match = ECHELLE_PATTERN.search(value) if isinstance(value, str) else None
    if match is None:
        return [None] * 4
    return [int(group) for group in match.groups()]


def load_raw(path: Path | str) -> pd.DataFrame:
    """Lit le fichier aria.xlsx brut (toutes les colonnes en texte, sauf le numéro ARIA)."""
    return pd.read_excel(path, dtype=str).astype({"Numéro ARIA": int})


def clean_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Transforme le tableau brut en tableau propre, prêt pour l'indexation et l'évaluation."""
    df = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()

    # Récit et titre nettoyés ; on écarte les accidents sans récit (rien à rechercher).
    df["contenu"] = df["contenu"].map(clean_text)
    df["titre"] = df["titre"].map(clean_text)
    df = df[df["contenu"] != ""]

    # Un numéro ARIA identifie un accident : on garde une seule ligne par numéro.
    df = df.drop_duplicates(subset="numero_aria").sort_values("numero_aria")

    # Dates au format JJ/MM/AAAA ; une date illisible devient NaT plutôt qu'une erreur.
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")

    for column in LABEL_COLUMNS:
        df[column] = df[column].map(split_labels)
    df["matieres"] = df["matieres"].map(split_matieres)

    echelle = pd.DataFrame(
        df["echelle"].map(parse_echelle).tolist(), columns=ECHELLE_COLUMNS, index=df.index
    )
    df = pd.concat([df.drop(columns="echelle"), echelle.astype("Int8")], axis=1)

    return df.reset_index(drop=True)


def document_text(df: pd.DataFrame) -> pd.Series:
    """Texte indexé pour chaque accident : le titre, puis le récit.

    Le titre résume souvent l'accident en quelques mots-clés (« Fuite d'ammoniac dans une
    laiterie ») : l'ajouter au récit renforce le signal sans allonger beaucoup le document.
    Toutes les méthodes de recherche indexent ce même texte, pour une comparaison équitable.
    """
    titre = df["titre"].fillna("").str.strip().str.rstrip(".")
    with_title = titre + ". " + df["contenu"]
    return with_title.where(titre != "", df["contenu"])


def save_processed(df: pd.DataFrame, path: Path | str) -> None:
    """Enregistre le tableau propre au format Parquet (garde les listes et les types)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_processed(path: Path | str) -> pd.DataFrame:
    """Relit le tableau propre produit par scripts/prepare_data.py."""
    df = pd.read_parquet(path)
    # Parquet relit les listes comme des tableaux NumPy : on revient à des listes Python.
    for column in [*LABEL_COLUMNS, "matieres"]:
        df[column] = df[column].map(list)
    return df
