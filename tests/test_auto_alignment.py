
import pytest

from src.alignment import smith_waterman
from src import auto_alignment


def test_auto_uses_cpu_for_small_matrix(monkeypatch):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        100,
    )

    def fail_if_gpu_called(*args, **kwargs):
        raise AssertionError("GPU should not be called")

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        fail_if_gpu_called,
    )

    result = auto_alignment.smith_waterman_auto(
        "ACGT",
        "ACGT",
    )

    assert result == smith_waterman("ACGT", "ACGT")


def test_auto_uses_gpu_when_both_thresholds_are_met(monkeypatch):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        100,
    )
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_SHORTER_SEQUENCE",
        5,
    )

    expected = smith_waterman("A" * 9, "A" * 9)

    def mock_gpu(query, reference, *args):
        return expected

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        mock_gpu,
    )

    result = auto_alignment.smith_waterman_auto(
        "A" * 9,
        "A" * 9,
    )

    assert result == expected


def test_auto_uses_cpu_when_shorter_sequence_is_too_small(
    monkeypatch,
):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        100,
    )
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_SHORTER_SEQUENCE",
        10,
    )

    def fail_if_gpu_called(*args, **kwargs):
        raise AssertionError("GPU should not be called")

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        fail_if_gpu_called,
    )

    query = "A" * 9
    reference = "A" * 99

    result = auto_alignment.smith_waterman_auto(
        query,
        reference,
    )

    assert result == smith_waterman(query, reference)


def test_auto_uses_matrix_size_for_asymmetric_sequences(
    monkeypatch,
):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        100,
    )
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_SHORTER_SEQUENCE",
        4,
    )

    expected = smith_waterman("A" * 19, "A" * 4)

    def mock_gpu(query, reference, *args):
        return expected

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        mock_gpu,
    )

    result = auto_alignment.smith_waterman_auto(
        "A" * 19,
        "A" * 4,
    )

    assert result == expected


def test_auto_falls_back_to_cpu_when_gpu_fails(
    monkeypatch,
):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        1,
    )
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_SHORTER_SEQUENCE",
        1,
    )

    def fail_gpu(*args, **kwargs):
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        fail_gpu,
    )

    query = "ACGT"
    reference = "ACGT"

    result = auto_alignment.smith_waterman_auto(
        query,
        reference,
    )

    assert result == smith_waterman(query, reference)


def test_auto_preserves_custom_scoring(monkeypatch):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        1,
    )
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_SHORTER_SEQUENCE",
        1,
    )

    query = "ACGTACGT"
    reference = "ACGTTCGT"

    expected = smith_waterman(
        query,
        reference,
        3,
        -2,
        -3,
    )

    def mock_gpu(
        query,
        reference,
        match_score,
        mismatch_score,
        gap_penalty,
    ):
        assert match_score == 3
        assert mismatch_score == -2
        assert gap_penalty == -3
        return expected

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        mock_gpu,
    )

    result = auto_alignment.smith_waterman_auto(
        query,
        reference,
        3,
        -2,
        -3,
    )

    assert result == expected


def test_auto_does_not_hide_invalid_sequence_errors(
    monkeypatch,
):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        1,
    )
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_SHORTER_SEQUENCE",
        1,
    )

    with pytest.raises(ValueError):
        auto_alignment.smith_waterman_auto(
            "ACGTX",
            "ACGT",
        )
