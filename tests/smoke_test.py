"""Smoke test for the SciLibMath v2 embedder (runs offline, needs weights).

Usage:
    python tests/smoke_test.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scilibmath import SciLibMathEmbedder, MODALITIES, EMBEDDING_DIM  # noqa: E402

STATEMENT = {
    "en": "Every natural number greater than 1 has a prime divisor",
    "ru": "Каждое натуральное число больше 1 имеет простой делитель",
    "lean": "theorem exists_prime_and_dvd {n : ℕ} (hn : n ≠ 1) : ∃ p, p.Prime ∧ p ∣ n",
    "latex": r"$\forall n > 1, \exists p ~\text{prime}, p \mid n$",
}
UNRELATED = "The determinant of a product equals the product of determinants"


def cos(a, b):
    return float(np.dot(a, b))


def main():
    emb = SciLibMathEmbedder()
    print(f"model={emb.version} dim={emb.embedding_dim} device={emb.device}")
    assert emb.embedding_dim == EMBEDDING_DIM

    # Mode 1: single modality -> vector
    vectors = {m: emb.embed(t, m) for m, t in STATEMENT.items()}
    v_other = emb.embed(UNRELATED, "en")
    for m, v in vectors.items():
        assert len(v) == EMBEDDING_DIM, f"{m}: wrong dim"
        assert abs(np.linalg.norm(v) - 1.0) < 1e-4, f"{m}: not normalized"

    same = cos(vectors["en"], vectors["ru"])
    diff = cos(vectors["en"], v_other)
    print(f"cos(en, ru) same object = {same:.3f}; cos(en, unrelated) = {diff:.3f}")
    assert same > diff + 0.2, "same-object similarity should clearly beat unrelated"

    # Mode 1, batch input
    batch = emb.embed([STATEMENT["en"], UNRELATED], "en")
    assert len(batch) == 2 and len(batch[0]) == EMBEDDING_DIM

    # Mode 2: multi-modality -> vectors + centroid
    res = emb.embed_object(STATEMENT)
    assert set(res["vectors"]) == set(STATEMENT)
    assert len(res["centroid"]) == EMBEDDING_DIM
    c_en = cos(res["centroid"], res["vectors"]["en"])
    c_other = cos(res["centroid"], v_other)
    print(f"cos(centroid, en) = {c_en:.3f}; cos(centroid, unrelated) = {c_other:.3f}")
    assert c_en > c_other + 0.2

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
