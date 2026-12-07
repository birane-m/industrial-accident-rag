"""Analyse les résultats de l'évaluation : incertitude, comparaisons, cas divergents.

Usage (après scripts/evaluate.py) :
    uv run python scripts/analyze_results.py
    uv run python scripts/analyze_results.py --questions eval/questions_v1.jsonl

Produit, pour un jeu de questions :
1. chaque mesure avec son intervalle de confiance à 95 % (bootstrap) ;
2. la comparaison appariée de chaque méthode avec une méthode de référence (BM25) ;
3. les résultats selon la part de mots de la question repris du récit d'origine ;
4. les questions où BM25 et bge-m3 divergent le plus, pour un examen à la main.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from accident_rag.config import load_config, project_path
from accident_rag.data import load_processed
from accident_rag.evaluation.questions import word_overlap
from accident_rag.evaluation.statistics import bootstrap_ci, paired_difference

MEASURES = ["rang_reciproque", "rappel@10", "ndcg@10", "recouvrement@10"]
LABELS = {"rang_reciproque": "MRR"}
ORIGIN = "accident d'origine"


def confidence_table(detail: pd.DataFrame) -> pd.DataFrame:
    """Moyenne et intervalle de confiance de chaque mesure, par méthode."""
    rows = []
    for method, group in detail.groupby("methode", sort=False):
        row = {"methode": method}
        for measure in MEASURES:
            mean, low, high = bootstrap_ci(group[measure])
            row[LABELS.get(measure, measure)] = f"{mean:.3f} [{low:.2f} ; {high:.2f}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index("methode")


def comparison_table(detail: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Écart de chaque méthode avec la référence, question par question."""
    wide = detail.pivot(index="id", columns="methode")
    rows = []
    for method in detail["methode"].unique():
        if method == reference:
            continue
        for measure in MEASURES:
            result = paired_difference(wide[measure][method], wide[measure][reference])
            rows.append(
                {
                    "methode": method,
                    "mesure": LABELS.get(measure, measure),
                    "ecart": f"{result['ecart']:+.3f}",
                    "ic_95": f"[{result['ic_bas']:+.3f} ; {result['ic_haut']:+.3f}]",
                    "reel": "oui" if result["significatif"] else "non",
                }
            )
    return pd.DataFrame(rows)


def overlap_table(detail: pd.DataFrame, questions: pd.DataFrame, narratives) -> pd.DataFrame:
    """MRR et recouvrement selon la part de mots de la question repris du récit (tiers)."""
    overlap = questions.set_index("id").apply(
        lambda q: word_overlap(q["question"], narratives[q["source"]]), axis=1
    )
    # Trois groupes de même taille ; le rang évite les bornes en double en cas d'égalité.
    groups = pd.qcut(overlap.rank(method="first"), 3, labels=["faible", "moyen", "fort"])
    data = detail.assign(
        mots_repris=detail["id"].map(groups), part=detail["id"].map(overlap)
    ).rename(columns={"rang_reciproque": "MRR"})
    table = data.pivot_table(
        index="mots_repris", columns="methode", values="MRR", aggfunc="mean", observed=True
    )
    bounds = data.groupby("mots_repris", observed=True)["part"].agg(["min", "max"])
    table.insert(
        0, "mots repris", bounds.apply(lambda b: f"{b['min']:.0%} à {b['max']:.0%}", axis=1)
    )
    return table


def divergent_cases(
    detail: pd.DataFrame, questions: pd.DataFrame, titles, a: str, b: str, n: int = 5
) -> pd.DataFrame:
    """Questions où le rang réciproque de a et de b diffère le plus, dans les deux sens."""
    wide = detail.pivot(index="id", columns="methode", values="rang_reciproque")
    difference = wide[a] - wide[b]
    # Les n questions où a fait nettement mieux, puis les n où b fait nettement mieux.
    better_a = difference[difference > 0].nlargest(n)
    better_b = difference[difference < 0].nsmallest(n)
    cases = pd.concat([better_a, better_b])
    q = questions.set_index("id")
    return pd.DataFrame(
        {
            f"RR {a}": wide.loc[cases.index, a].round(2),
            f"RR {b}": wide.loc[cases.index, b].round(2),
            "question": q.loc[cases.index, "question"],
            ORIGIN: q.loc[cases.index, "source"].map(titles),
        }
    )


def main() -> int:
    config = load_config()
    settings = config["evaluation"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=project_path(settings["questions_path"]))
    parser.add_argument("--reference", default="bm25", help="méthode de référence")
    args = parser.parse_args()

    results_dir = project_path(settings["results_dir"])
    stem = f"evaluation_recherche_{args.questions.stem}"
    detail_path = results_dir / f"{stem}_detail.csv"
    if not detail_path.exists():
        print(f"Résultats introuvables : {detail_path}\nLancer d'abord scripts/evaluate.py")
        return 1
    detail = pd.read_csv(detail_path)
    questions = pd.read_json(args.questions, lines=True)
    df = load_processed(project_path(config["data"]["processed_path"])).set_index("numero_aria")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    outputs = {
        "intervalles": confidence_table(detail),
        "comparaisons": comparison_table(detail, args.reference),
        "mots_repris": overlap_table(detail, questions, df["contenu"]),
    }
    titles = {
        "intervalles": "1. Mesures et intervalles de confiance à 95 % (bootstrap)",
        "comparaisons": f"2. Écart avec {args.reference}, question par question",
        "mots_repris": "3. MRR selon la part de mots de la question repris du récit",
    }
    for key, table in outputs.items():
        print(f"\n{titles[key]}\n")
        print(table.to_string())
        table.to_csv(results_dir / f"analyse_{args.questions.stem}_{key}.csv")

    if {"bm25", "bge-m3"} <= set(detail["methode"]):
        cases = divergent_cases(detail, questions, df["titre"], "bm25", "bge-m3")
        cases.to_csv(results_dir / f"analyse_{args.questions.stem}_divergences.csv")
        print("\n4. Questions où BM25 et bge-m3 divergent le plus (RR : rang réciproque)\n")
        for case_id, case in cases.iterrows():
            print(f"{case_id}  RR bm25 = {case['RR bm25']}, RR bge-m3 = {case['RR bge-m3']}")
            print(f"     question : {case['question']}")
            print(f"     origine  : {case[ORIGIN]}")
    print(f"\nTableaux enregistrés dans {results_dir}/analyse_{args.questions.stem}_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
