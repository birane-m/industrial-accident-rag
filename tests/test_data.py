"""Tests du chargement et du nettoyage des données (sur de petits exemples construits à la main)."""

import pandas as pd
import pytest

from accident_rag.data import (
    COLUMNS,
    clean_dataframe,
    clean_text,
    document_text,
    load_processed,
    parse_echelle,
    save_processed,
    split_labels,
    split_matieres,
)

# --- clean_text --------------------------------------------------------------------------


def test_clean_text_supprime_espaces_et_lignes_vides():
    raw = "\n\nUne fuite\xa0d'ammoniac   se produit.\n\n\n\nLes secours interviennent.\n\n"
    assert clean_text(raw) == "Une fuite d'ammoniac se produit.\nLes secours interviennent."


def test_clean_text_valeur_manquante():
    assert clean_text(float("nan")) == ""


def test_clean_text_normalise_unicode():
    # « é » écrit en deux caractères (e + accent combinant) devient un seul caractère.
    assert clean_text("café") == "café"


# --- split_labels ------------------------------------------------------------------------


def test_split_labels_simple():
    assert split_labels("Incendie, Explosion") == ["Incendie", "Explosion"]


def test_split_labels_virgule_sans_espace():
    assert split_labels("Explosion, BLEVE,Incendie") == ["Explosion", "BLEVE", "Incendie"]


def test_split_labels_garde_virgule_precedee_d_un_espace():
    value = "Défauts matériels, Perte de confinement , étanchéité (sans rupture)"
    assert split_labels(value) == [
        "Défauts matériels",
        "Perte de confinement , étanchéité (sans rupture)",
    ]


def test_split_labels_garde_virgules_entre_parentheses():
    value = "Filtre, Traitement mécanique (tour, fraise, laminoir)"
    assert split_labels(value) == ["Filtre", "Traitement mécanique (tour, fraise, laminoir)"]


def test_split_labels_retire_doublons_et_vides():
    assert split_labels("Autre, , Autre,Panne") == ["Autre", "Panne"]


@pytest.mark.parametrize("value", [None, float("nan"), "", "   "])
def test_split_labels_valeur_vide(value):
    assert split_labels(value) == []


# --- split_matieres ----------------------------------------------------------------------


def test_split_matieres_virgule_dans_un_nom():
    value = "[121-69-7] N,N-DIMETHYLANILINE,[7664-41-7] AMMONIAC"
    assert split_matieres(value) == ["[121-69-7] N,N-DIMETHYLANILINE", "[7664-41-7] AMMONIAC"]


def test_split_matieres_virgules_orphelines():
    assert split_matieres(",,,[A-C016] FLUORURE") == ["[A-C016] FLUORURE"]


# --- parse_echelle -----------------------------------------------------------------------


def test_parse_echelle():
    assert parse_echelle("5H, 0En, 0Ec, 6M") == [5, 0, 0, 6]


def test_parse_echelle_illisible():
    assert parse_echelle("inconnu") == [None, None, None, None]


# --- clean_dataframe ---------------------------------------------------------------------


def make_raw(rows: list[dict]) -> pd.DataFrame:
    """Construit un tableau au format du fichier brut, colonnes manquantes à vide."""
    raw = pd.DataFrame(rows).reindex(columns=list(COLUMNS))
    return raw.astype({"Numéro ARIA": int})


@pytest.fixture
def raw():
    return make_raw(
        [
            {
                "Numéro ARIA": 2,
                "Titre": "Fuite d'ammoniac",
                "Date": "15/03/2010",
                "Causes premières": "Défauts matériels, Perte de confinement , étanchéité",
                "Echelle": "1H, 0En, 0Ec, 2M",
                "Contenu": "\n\nFuite sur une vanne.\n\n",
            },
            {  # doublon du numéro 2 : doit disparaître
                "Numéro ARIA": 2,
                "Date": "15/03/2010",
                "Echelle": "1H, 0En, 0Ec, 2M",
                "Contenu": "Fuite sur une vanne.",
            },
            {  # récit vide : doit disparaître
                "Numéro ARIA": 3,
                "Date": "01/01/2000",
                "Echelle": "0H, 0En, 0Ec, 0M",
                "Contenu": "\n\n",
            },
            {
                "Numéro ARIA": 1,
                "Date": "date illisible",
                "Echelle": "0H, 0En, 0Ec, 0M",
                "Contenu": "Incendie dans un entrepôt.",
            },
        ]
    )


def test_clean_dataframe_lignes_conservees(raw):
    df = clean_dataframe(raw)
    assert df["numero_aria"].tolist() == [1, 2]  # trié, sans doublon ni récit vide


def test_clean_dataframe_colonnes(raw):
    df = clean_dataframe(raw)
    assert "echelle" not in df.columns
    assert {"echelle_humain", "echelle_matieres", "contenu", "causes_premieres"} <= set(df.columns)


def test_clean_dataframe_valeurs(raw):
    df = clean_dataframe(raw).set_index("numero_aria")
    assert df.loc[2, "contenu"] == "Fuite sur une vanne."
    expected = ["Défauts matériels", "Perte de confinement , étanchéité"]
    assert df.loc[2, "causes_premieres"] == expected
    assert df.loc[1, "causes_premieres"] == []
    assert df.loc[2, "date"] == pd.Timestamp("2010-03-15")
    assert pd.isna(df.loc[1, "date"])
    assert df.loc[2, "echelle_matieres"] == 2


def test_document_text():
    df = pd.DataFrame(
        {
            "titre": ["Fuite d'ammoniac.", "", None],
            "contenu": ["Une vanne fuit.", "Incendie.", "Explosion."],
        }
    )
    assert document_text(df).tolist() == [
        "Fuite d'ammoniac. Une vanne fuit.",
        "Incendie.",
        "Explosion.",
    ]


def test_aller_retour_parquet(raw, tmp_path):
    pytest.importorskip("pyarrow")
    df = clean_dataframe(raw)
    save_processed(df, tmp_path / "accidents.parquet")
    reloaded = load_processed(tmp_path / "accidents.parquet")
    assert reloaded["causes_premieres"].tolist() == df["causes_premieres"].tolist()
    assert reloaded["numero_aria"].tolist() == df["numero_aria"].tolist()
