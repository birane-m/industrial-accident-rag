"""Tests du calcul des embeddings par morceaux, avec reprise après interruption."""

import numpy as np
import pytest
from conftest import FakeEmbedder

from accident_rag.indexing import benchmark, embed_corpus, format_duration
from accident_rag.retrieval.dense import load_embeddings

IDS = list(range(1, 11))
TEXTS = [f"accident numéro {i} incendie fuite explosion"[: 20 + i] for i in IDS]


def run(embedder, directory, ids=IDS, model="faux"):
    return embed_corpus(
        embedder, ids, TEXTS, directory, model=model, batch_size=2, checkpoint_every=4, log=print
    )


def test_calcul_complet(tmp_path):
    vectors = run(FakeEmbedder(), tmp_path)
    ids, saved, model = load_embeddings(tmp_path)
    assert ids == IDS and model == "faux"
    assert np.allclose(saved, vectors)
    assert np.allclose(vectors, FakeEmbedder().embed(TEXTS))  # même ordre que les textes
    assert not (tmp_path / "parts").exists()  # morceaux supprimés une fois assemblés


def test_reprise_apres_interruption(tmp_path):
    # 10 récits, morceaux de 4, lots de 2 : 2 appels par morceau.
    # Interruption au 5e appel : les 2 premiers morceaux (8 récits) sont déjà sur le disque.
    with pytest.raises(KeyboardInterrupt):
        run(FakeEmbedder(fail_after=4), tmp_path)
    assert sorted(p.name for p in (tmp_path / "parts").glob("*.npy")) == [
        "part_00000.npy",
        "part_00001.npy",
    ]

    second = FakeEmbedder()
    vectors = run(second, tmp_path)
    assert second.calls == [TEXTS[8:10]]  # seul le dernier morceau est recalculé
    assert np.allclose(vectors, FakeEmbedder().embed(TEXTS))


def test_reprise_refusee_si_le_calcul_a_change(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run(FakeEmbedder(fail_after=2), tmp_path)
    with pytest.raises(ValueError):
        run(FakeEmbedder(), tmp_path, model="autre-modele")


def test_benchmark_positif():
    assert benchmark(FakeEmbedder(), TEXTS, n=6, batch_size=2) > 0


def test_format_duration():
    assert format_duration(45) == "45 s"
    assert format_duration(750) == "12 min 30 s"
    assert format_duration(4 * 3600 + 5 * 60) == "4 h 05 min"
