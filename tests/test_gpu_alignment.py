
"""
GeneWeaver - GPU Alignment Tests

Validates OpenCL GPU Smith-Waterman results against
the CPU reference implementation.
"""

import pytest

from src.alignment import smith_waterman
from src.gpu_alignment import smith_waterman_gpu


@pytest.fixture(scope="module")
def gpu_available():
    """Check whether an OpenCL GPU is available."""

    try:
        from src.gpu_alignment import _get_opencl_resources

        _get_opencl_resources()
        return True

    except RuntimeError:
        return False


@pytest.fixture
def require_gpu(gpu_available):
    """Skip GPU tests when OpenCL GPU is unavailable."""

    if not gpu_available:
        pytest.skip("OpenCL GPU is not available.")


@pytest.mark.parametrize(
    "query, reference",
    [
        ("ACGT", "ACGT"),
        ("TTACGTAA", "GGACGTCC"),
        ("AAAA", "TTTT"),
        ("ACGT", "AGT"),
        ("NNNN", "NNNN"),
        ("ARYN", "ARYN"),
        ("GATTACA", "GCATGCT"),
        ("ACGTRYSWKMBDHVN", "ACGTRYSWKMBDHVN"),
    ],
)
def test_gpu_matches_cpu(query, reference, require_gpu):
    """GPU and CPU must return identical alignment results."""

    cpu_result = smith_waterman(query, reference)
    gpu_result = smith_waterman_gpu(query, reference)

    assert gpu_result == cpu_result


@pytest.mark.parametrize(
    "query, reference, match, mismatch, gap",
    [
        ("ACGT", "ACGT", 3, -2, -1),
        ("ACGT", "AGT", 2, -1, -3),
        ("AACCGG", "AATCGG", 4, -2, -2),
    ],
)
def test_gpu_custom_scoring(
    query,
    reference,
    match,
    mismatch,
    gap,
    require_gpu,
):
    """GPU must support custom scoring parameters."""

    cpu_result = smith_waterman(
        query,
        reference,
        match_score=match,
        mismatch_score=mismatch,
        gap_penalty=gap,
    )

    gpu_result = smith_waterman_gpu(
        query,
        reference,
        match_score=match,
        mismatch_score=mismatch,
        gap_penalty=gap,
    )

    assert gpu_result == cpu_result


def test_gpu_empty_query():
    """GPU API must reject an empty query."""

    with pytest.raises(ValueError):
        smith_waterman_gpu("", "ACGT")


def test_gpu_empty_reference():
    """GPU API must reject an empty reference."""

    with pytest.raises(ValueError):
        smith_waterman_gpu("ACGT", "")


def test_gpu_invalid_query():
    """GPU API must reject invalid query symbols."""

    with pytest.raises(ValueError):
        smith_waterman_gpu("ACGTX", "ACGT")


def test_gpu_invalid_reference():
    """GPU API must reject invalid reference symbols."""

    with pytest.raises(ValueError):
        smith_waterman_gpu("ACGT", "ACGTX")


def test_gpu_non_string_query():
    """GPU API must reject a non-string query."""

    with pytest.raises(TypeError):
        smith_waterman_gpu(None, "ACGT")


def test_gpu_non_string_reference():
    """GPU API must reject a non-string reference."""

    with pytest.raises(TypeError):
        smith_waterman_gpu("ACGT", None)
