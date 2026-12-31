"""Rolling polynomial hash for causal byte n-gram embeddings and Engrams.

Two properties the construction depends on:

*Causal.* ``g_{i,n}`` ends at ``i`` and reads only bytes at or before it, so
nothing has to be masked for autoregression.

*Rolling.* The size-``n+1`` hash is the size-``n`` hash plus one more term, so
every n-gram size at a position comes out of a single accumulation rather than
one pass per size.

The constants below are load-bearing: saved checkpoints index the exact same
tables, and ``reference_ngram_hashes`` is the executable definition.
"""

from __future__ import annotations

import numpy as np

#: Mersenne prime modulus (2^31 - 1). Keeps ``byte * P**lag`` inside int64.
HASH_MODULUS = 2147483647
#: Polynomial base.
HASH_BASE = 1000003
#: Stand-in byte for positions before the start of the sequence.
HASH_PAD = 0


def hash_bases(max_ngram_size: int) -> list[int]:
    """``P**lag mod M`` for each lag, precomputed."""
    bases = []
    power = 1
    for _ in range(max_ngram_size):
        bases.append(power)
        power = (power * HASH_BASE) % HASH_MODULUS
    return bases


def reference_ngram_hashes(
    input_ids: np.ndarray, ngram_sizes: tuple[int, ...], vocab_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(indices, valid)`` for each n-gram size, shaped ``[len(sizes), B, L]``.

    ``valid`` is False where the n-gram would reach past the start of the
    sequence. Callers additionally drop positions their attention mask rejects.
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    batch, length = ids.shape
    bases = hash_bases(max(ngram_sizes))
    running = np.zeros((batch, length), dtype=np.int64)
    indices = np.zeros((len(ngram_sizes), batch, length), dtype=np.int64)
    valid = np.zeros((len(ngram_sizes), batch, length), dtype=bool)
    wanted = {size: position for position, size in enumerate(ngram_sizes)}
    for lag in range(max(ngram_sizes)):
        shifted = np.full((batch, length), HASH_PAD, dtype=np.int64)
        if lag < length:
            shifted[:, lag:] = ids[:, : length - lag]
        running = (running + shifted * bases[lag]) % HASH_MODULUS
        size = lag + 1
        if size in wanted:
            slot = wanted[size]
            indices[slot] = running % vocab_size
            valid[slot] = np.arange(length)[None, :] >= size - 1
    return indices, valid
