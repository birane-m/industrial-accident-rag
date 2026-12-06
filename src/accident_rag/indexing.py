"""Calcul des embeddings de tout le corpus, avec sauvegarde progressive et reprise.

Sur un processeur sans carte graphique, encoder 54 000 récits peut prendre plusieurs heures.
Le calcul est donc découpé en morceaux (par défaut 2 048 récits) enregistrés au fur et à
mesure dans un sous-dossier parts/. Si le calcul est interrompu, il suffit de relancer la même
commande : les morceaux déjà présents sont conservés et le calcul reprend au suivant.
"""

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from accident_rag.embeddings import Embedder
from accident_rag.retrieval.dense import save_embeddings


def _embed_in_batches(embedder: Embedder, texts: Sequence[str], batch_size: int) -> np.ndarray:
    """Encode une liste de textes par lots successifs de batch_size textes."""
    batches = [
        embedder.embed(texts[start : start + batch_size])
        for start in range(0, len(texts), batch_size)
    ]
    return np.concatenate(batches)


def _plan(ids: Sequence[int], model: str, checkpoint_every: int) -> dict:
    """Décrit le calcul en cours, pour vérifier qu'une reprise porte bien sur le même calcul."""
    ids_digest = hashlib.sha256(json.dumps([int(i) for i in ids]).encode()).hexdigest()
    return {"model": model, "ids_sha256": ids_digest, "checkpoint_every": checkpoint_every}


def format_duration(seconds: float) -> str:
    """Écrit une durée lisible : 4 h 05 min, 12 min 30 s..."""
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"


def embed_corpus(
    embedder: Embedder,
    ids: Sequence[int],
    texts: Sequence[str],
    directory: Path | str,
    model: str,
    batch_size: int = 32,
    checkpoint_every: int = 2048,
    log: Callable[[str], None] = print,
) -> np.ndarray:
    """Encode tout le corpus et enregistre le résultat dans `directory`.

    Renvoie la matrice des embeddings (une ligne par texte, dans l'ordre de `ids`).
    """
    if len(ids) != len(texts):
        raise ValueError("ids et texts doivent avoir la même longueur")
    directory = Path(directory)
    parts_dir = directory / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    # Un calcul déjà commencé ne peut être repris que s'il porte sur les mêmes données.
    plan = _plan(ids, model, checkpoint_every)
    plan_file = parts_dir / "plan.json"
    if plan_file.exists():
        if json.loads(plan_file.read_text(encoding="utf-8")) != plan:
            raise ValueError(
                f"{parts_dir} contient un calcul différent (autre modèle ou autres données). "
                "Supprimer ce dossier pour repartir de zéro."
            )
        log(f"Reprise du calcul existant dans {parts_dir}")
    else:
        plan_file.write_text(json.dumps(plan), encoding="utf-8")

    n_parts = math.ceil(len(ids) / checkpoint_every)
    started = time.perf_counter()
    done_this_session = 0
    for part in range(n_parts):
        part_file = parts_dir / f"part_{part:05d}.npy"
        if part_file.exists():
            continue
        start, end = part * checkpoint_every, min(len(ids), (part + 1) * checkpoint_every)
        vectors = _embed_in_batches(embedder, texts[start:end], batch_size)

        # Écriture dans un fichier temporaire puis renommage : un morceau présent sur le
        # disque est toujours complet, même si le programme est arrêté pendant l'écriture.
        temporary = part_file.with_suffix(".tmp")
        with open(temporary, "wb") as f:
            np.save(f, vectors)
        os.replace(temporary, part_file)

        done_this_session += end - start
        elapsed = time.perf_counter() - started
        remaining = (len(ids) - end) * elapsed / done_this_session
        log(
            f"{end}/{len(ids)} récits encodés ({done_this_session / elapsed:.1f} récits/s, "
            f"reste environ {format_duration(remaining)})"
        )

    vectors = np.concatenate([np.load(parts_dir / f"part_{p:05d}.npy") for p in range(n_parts)])
    save_embeddings(directory, ids, vectors, model)
    shutil.rmtree(parts_dir)  # les morceaux ne servent plus une fois la matrice assemblée
    log(f"Embeddings enregistrés : {directory} ({vectors.shape[0]} x {vectors.shape[1]})")
    return vectors


def benchmark(
    embedder: Embedder,
    texts: Sequence[str],
    n: int = 500,
    batch_size: int = 32,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> float:
    """Mesure la vitesse d'encodage (récits par seconde) sur n récits tirés au hasard.

    Le tirage aléatoire donne un échantillon représentatif des longueurs de récits. Un premier
    lot, non chronométré, laisse à Ollama le temps de charger le modèle en mémoire.
    """
    sample = random.Random(seed).sample(list(texts), min(n, len(texts)))
    log("Chargement du modèle...")
    embedder.embed(sample[:batch_size])  # non chronométré
    start = time.perf_counter()
    for begin in range(0, len(sample), batch_size):
        embedder.embed(sample[begin : begin + batch_size])
        done = min(begin + batch_size, len(sample))
        log(f"  {done}/{len(sample)} récits ({done / (time.perf_counter() - start):.1f} récits/s)")
    return len(sample) / (time.perf_counter() - start)
