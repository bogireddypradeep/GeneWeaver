
import pytest

from src.alignment import smith_waterman
from src import auto_alignment


def configure_thresholds(monkeypatch, cells=100, shorter=5):
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_CELLS",
        cells,
    )
    monkeypatch.setattr(
        auto_alignment,
        "GPU_32_MIN_SHORTER_SEQUENCE",
        shorter,
    )


def test_matrix_one_below_threshold_uses_cpu(monkeypatch):
    configure_thresholds(monkeypatch, cells=100, shorter=5)

    def fail_if_gpu_called(*args, **kwargs):
        raise AssertionError("GPU should not be called")

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        fail_if_gpu_called,
    )

    # (9 + 1) * (8 + 1) = 90 cells
    query = "A" * 9
    reference = "A" * 8

    result = auto_alignment.smith_waterman_auto(query, reference)

    assert result == smith_waterman(query, reference)


def test_matrix_exactly_at_threshold_uses_gpu(monkeypatch):
    configure_thresholds(monkeypatch, cells=100, shorter=5)

    query = "A" * 9
    reference = "A" * 9

    expected = smith_waterman(query, reference)
    calls = []

    def mock_gpu(query, reference, *args):
        calls.append(True)
        return expected

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        mock_gpu,
    )

    result = auto_alignment.smith_waterman_auto(query, reference)

    assert result == expected
    assert len(calls) == 1


def test_shorter_sequence_one_below_threshold_uses_cpu(monkeypatch):
    configure_thresholds(monkeypatch, cells=100, shorter=5)

    def fail_if_gpu_called(*args, **kwargs):
        raise AssertionError("GPU should not be called")

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        fail_if_gpu_called,
    )

    query = "A" * 4
    reference = "A" * 99

    result = auto_alignment.smith_waterman_auto(query, reference)

    assert result == smith_waterman(query, reference)


def test_shorter_sequence_exactly_at_threshold_uses_gpu(monkeypatch):
    configure_thresholds(monkeypatch, cells=100, shorter=5)

    query = "A" * 5
    reference = "A" * 19

    expected = smith_waterman(query, reference)
    calls = []

    def mock_gpu(query, reference, *args):
        calls.append(True)
        return expected

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        mock_gpu,
    )

    result = auto_alignment.smith_waterman_auto(query, reference)

    assert result == expected
    assert len(calls) == 1


def test_non_runtime_gpu_exception_is_not_silently_hidden(monkeypatch):
    configure_thresholds(monkeypatch, cells=1, shorter=1)

    def fail_gpu(*args, **kwargs):
        raise ValueError("Unexpected GPU error")

    monkeypatch.setattr(
        auto_alignment,
        "smith_waterman_gpu_tiled_32",
        fail_gpu,
    )

    with pytest.raises(ValueError, match="Unexpected GPU error"):
        auto_alignment.smith_waterman_auto("ACGT", "ACGT")


@pytest.mark.parametrize(
    "query,reference",
    [
        ("ACGT", "ACGT"),
        ("AAAA", "TTTT"),
        ("ACGTACGT", "ACGTTTGT"),
        ("ACGT" * 5, "ACGT" * 3),
        ("A" * 10, "A" * 30),
        ("GATTACA", "GCATGCU".replace("U", "T")),
    ],
)
def test_cpu_dispatch_matches_reference_results(
    monkeypatch,
    query,
    reference,
):
    # Force CPU dispatch for these correctness cases.
    configure_thresholds(monkeypatch, cells=10**12, shorter=1)

    result = auto_alignment.smith_waterman_auto(query, reference)
    expected = smith_waterman(query, reference)

    assert result == expected
