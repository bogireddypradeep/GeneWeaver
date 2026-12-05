
import pytest

from src.alignment import smith_waterman
from src.gpu_alignment_tiled import smith_waterman_gpu_tiled


@pytest.mark.parametrize(
    "query,reference",
    [
        ("ACGT", "ACGT"),
        ("A", "A"),
        ("ACGTACGT", "ACGTACGT"),
        ("ACGT" * 4, "ACGT" * 4),
        ("ACGT" * 5, "ACGT" * 5),
        ("ACGT" * 8, "TGCA" * 8),
        ("ACGT" * 17, "ACGT" * 17),
        ("NNNN", "NNNN"),
        ("ARYN", "ARYN"),
        ("GATTACA", "GCATGCT"),
    ],
)
def test_tiled_gpu_matches_cpu(query, reference):
    cpu_result = smith_waterman(query, reference)
    gpu_result = smith_waterman_gpu_tiled(query, reference)

    assert gpu_result == cpu_result


def test_tiled_gpu_custom_scoring():
    query = "ACGTACGT"
    reference = "ACGTTCGT"

    cpu_result = smith_waterman(
        query, reference, 3, -2, -3
    )

    gpu_result = smith_waterman_gpu_tiled(
        query, reference, 3, -2, -3
    )

    assert gpu_result == cpu_result


def test_tiled_gpu_invalid_sequence():
    with pytest.raises(ValueError):
        smith_waterman_gpu_tiled("ACGTX", "ACGT")

import random


@pytest.mark.parametrize(
    "query_length,reference_length,seed",
    [
        (15, 17, 1),
        (16, 16, 2),
        (17, 19, 3),
        (31, 33, 4),
        (32, 32, 5),
        (33, 35, 6),
        (64, 48, 7),
        (100, 120, 8),
        (250, 200, 9),
        (500, 500, 10),
    ],
)
def test_tiled_gpu_random_sequences(
    query_length, reference_length, seed
):
    rng = random.Random(seed)
    bases = "ACGT"

    query = "".join(
        rng.choices(bases, k=query_length)
    )
    reference = "".join(
        rng.choices(bases, k=reference_length)
    )

    assert smith_waterman_gpu_tiled(
        query, reference
    ) == smith_waterman(query, reference)


def test_tiled_gpu_preserves_first_maximum():
    query = "ACGTACGT"
    reference = "ACGTACGT" + "T" * 260 + "ACGTACGT"

    cpu_result = smith_waterman(query, reference)
    gpu_result = smith_waterman_gpu_tiled(query, reference)

    assert gpu_result == cpu_result
    assert gpu_result.score == 16
    assert gpu_result.reference_start == 0
    assert gpu_result.reference_end == 8



def test_tiled_gpu_zero_score_alignment():
    query = "AAAA"
    reference = "TTTT"

    cpu_result = smith_waterman(query, reference)
    gpu_result = smith_waterman_gpu_tiled(query, reference)

    assert gpu_result == cpu_result
    assert gpu_result.score == 0
    assert gpu_result.aligned_query == ""
    assert gpu_result.aligned_reference == ""