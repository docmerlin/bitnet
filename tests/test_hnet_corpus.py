"""Unit tests for memory-mapped raw byte corpora (`hnet.data.ByteCorpus`)."""

from __future__ import annotations

import numpy as np
import pytest

from hnet.data import ByteCorpus, write_byte_corpus


def _corpus_file(tmp_path, size=4096, seed=0, name="corpus.bin"):
    payload = np.random.default_rng(seed).integers(0, 256, size=size, dtype=np.uint8).tobytes()
    return write_byte_corpus(tmp_path / name, payload)


def test_corpus_maps_bytes_into_the_vocabulary(tmp_path):
    path = write_byte_corpus(tmp_path / "abc.bin", bytes([0, 1, 255, 7, 9, 3, 4, 5]))
    corpus = ByteCorpus(path, seq_len=4, offset=4)
    batch = corpus.batch([0])
    assert batch["tokens"][0].tolist() == [4, 5, 259, 11]
    assert batch["mask"].all()
    assert batch["tokens"].dtype == np.int32


def test_corpus_chunks_without_overlap_by_default(tmp_path):
    path = write_byte_corpus(tmp_path / "c.bin", bytes(range(20)))
    corpus = ByteCorpus(path, seq_len=5)
    assert len(corpus) == 4
    tokens = corpus.batch(range(4))["tokens"]
    assert tokens[0].tolist() == [4, 5, 6, 7, 8]
    assert tokens[1].tolist() == [9, 10, 11, 12, 13]


def test_stride_is_opt_in(tmp_path):
    path = write_byte_corpus(tmp_path / "c.bin", bytes(range(20)))
    assert len(ByteCorpus(path, seq_len=5, stride=1)) == 16


def test_sequences_never_straddle_two_files(tmp_path):
    first = write_byte_corpus(tmp_path / "a.bin", bytes([1] * 7))
    second = write_byte_corpus(tmp_path / "b.bin", bytes([2] * 7))
    corpus = ByteCorpus([first, second], seq_len=5)
    assert len(corpus) == 2
    tokens = corpus.batch([0, 1])["tokens"]
    assert set(tokens[0].tolist()) == {5}
    assert set(tokens[1].tolist()) == {6}


def test_short_and_empty_files_are_skipped(tmp_path):
    empty = write_byte_corpus(tmp_path / "empty.bin", b"")
    tiny = write_byte_corpus(tmp_path / "tiny.bin", b"ab")
    usable = write_byte_corpus(tmp_path / "ok.bin", bytes(range(20)))
    assert len(ByteCorpus([empty, tiny, usable], seq_len=10)) == 2


def test_corpus_with_nothing_usable_is_refused(tmp_path):
    tiny = write_byte_corpus(tmp_path / "tiny.bin", b"ab")
    with pytest.raises(ValueError, match="holds 10 bytes"):
        ByteCorpus(tiny, seq_len=10)


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="corpus file not found"):
        ByteCorpus(tmp_path / "nope.bin", seq_len=4)


def test_degenerate_seq_len_is_refused(tmp_path):
    path = _corpus_file(tmp_path)
    with pytest.raises(ValueError, match="seq_len must exceed 1"):
        ByteCorpus(path, seq_len=1)


def test_corpus_index_is_per_file_not_per_sequence(tmp_path):
    paths = [write_byte_corpus(tmp_path / f"{i}.bin", bytes(range(40))) for i in range(3)]
    corpus = ByteCorpus(paths, seq_len=8, stride=2)
    assert not hasattr(corpus, "_all_starts")
    assert not hasattr(corpus, "_all_files")
    assert corpus._counts.shape == (3,)
    assert corpus._cumulative.shape == (3,)
    assert corpus._counts.tolist() == [17, 17, 17]
    assert len(corpus) == 51


def test_corpus_searchsorted_matches_explicit_file_offsets(tmp_path):
    first = write_byte_corpus(tmp_path / "a.bin", bytes(range(20)))
    second = write_byte_corpus(tmp_path / "b.bin", bytes(range(50, 80)))
    seq_len, stride, offset = 5, 3, 4
    corpus = ByteCorpus([first, second], seq_len=seq_len, stride=stride, offset=offset)
    files = [
        np.frombuffer(first.read_bytes(), dtype=np.uint8),
        np.frombuffer(second.read_bytes(), dtype=np.uint8),
    ]
    expected_rows = []
    for data in files:
        for start in range(0, data.size - seq_len + 1, stride):
            expected_rows.append((data[start : start + seq_len].astype(np.int32) + offset).tolist())
    assert len(corpus) == len(expected_rows)
    order = [0, len(corpus) - 1, 1, len(corpus) // 2]
    tokens = corpus.batch(order)["tokens"]
    for row, index in enumerate(order):
        assert tokens[row].tolist() == expected_rows[index]
