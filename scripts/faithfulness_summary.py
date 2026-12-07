"""Résume la relecture de la fidélité, une fois la grille d'annotation remplie.

Usage :
    uv run python scripts/faithfulness_summary.py

Lit la colonne « verdict » de la grille (S, P ou N) et calcule la part d'affirmations
soutenues, partiellement soutenues et non soutenues, avec un intervalle de confiance par
bootstrap sur les réponses (les affirmations d'une même réponse ne sont pas indépendantes).
"""

import sys

import numpy as np
import pandas as pd

from accident_rag.config import load_config, project_path
from accident_rag.evaluation.statistics import bootstrap_ci

VERDICTS = {"S": "soutenues", "P": "partiellement soutenues", "N": "non soutenues"}


def main() -> int:
    config = load_config()
    grid_path = project_path(config["evaluation"]["faithfulness"]["grid_path"])
    grid = pd.read_csv(grid_path, dtype=str).fillna("")
    grid["verdict"] = grid["verdict"].str.strip().str.upper()

    claims = grid[grid["suggestion"] == "non"]
    missing = claims[~claims["verdict"].isin(list(VERDICTS))]
    if len(missing):
        print(f"{len(missing)} affirmations sans verdict valide (S, P ou N), par exemple :")
        print(missing[["id", "num", "affirmation"]].head().to_string(index=False))
        return 1

    print(f"{claims['id'].nunique()} réponses, {len(claims)} affirmations citées, ", end="")
    print(f"{(grid['suggestion'] == 'oui').sum()} pistes complémentaires (non évaluées)\n")

    rows = []
    for code, label in VERDICTS.items():
        # Part par réponse, puis moyenne et intervalle sur les réponses.
        per_answer = claims.groupby("id")["verdict"].apply(lambda v, code=code: np.mean(v == code))
        mean, low, high = bootstrap_ci(per_answer)
        overall = (claims["verdict"] == code).mean()
        rows.append(
            {
                "verdict": label,
                "part des affirmations": f"{overall:.0%}",
                "moyenne par réponse [IC 95 %]": f"{mean:.0%} [{low:.0%} ; {high:.0%}]",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    by_section = pd.crosstab(claims["partie"], claims["verdict"], normalize="index")
    print("\nPar partie de la réponse :\n")
    print((by_section * 100).round(0).astype(int).astype(str).add(" %").to_string())

    with_error = claims.groupby("id")["verdict"].apply(lambda v: (v == "N").any()).mean()
    invented = (grid["citations_inventees"] != "").sum()
    print(f"\nRéponses avec au moins une affirmation non soutenue : {with_error:.0%}")
    print(f"Affirmations contenant une citation inventée : {invented}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
