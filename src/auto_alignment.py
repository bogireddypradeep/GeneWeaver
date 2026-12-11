
"""
GeneWeaver - Automatic CPU/GPU Smith-Waterman Dispatcher.

Selects CPU or experimental GPU 16x32 alignment using:
- Alignment matrix size
- Length of the shorter sequence

The thresholds are provisional and based on Day 16
benchmarks on Intel Iris Xe hardware.
"""

from src.alignment import AlignmentResult, smith_waterman
from src.gpu_alignment_tiled_32 import smith_waterman_gpu_tiled_32


# Conservative GPU dispatch thresholds.
GPU_32_MIN_CELLS = 25_000_000
GPU_32_MIN_SHORTER_SEQUENCE = 2_500


def smith_waterman_auto(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """
    Automatically select CPU or GPU 16x32 alignment.

    Use the CPU when:
    - The alignment matrix is below the cell threshold.
    - The shorter sequence is below the minimum length.

    Otherwise, attempt GPU alignment.

    If GPU initialization or execution fails with RuntimeError,
    fall back to the CPU implementation.
    """

    matrix_cells = (
        (len(query) + 1) * (len(reference) + 1)
    )

    shorter_sequence = min(
        len(query),
        len(reference),
    )

    use_gpu = (
        matrix_cells >= GPU_32_MIN_CELLS
        and shorter_sequence >= GPU_32_MIN_SHORTER_SEQUENCE
    )

    if not use_gpu:
        return smith_waterman(
            query,
            reference,
            match_score,
            mismatch_score,
            gap_penalty,
        )

    try:
        return smith_waterman_gpu_tiled_32(
            query,
            reference,
            match_score,
            mismatch_score,
            gap_penalty,
        )

    except RuntimeError:
        return smith_waterman(
            query,
            reference,
            match_score,
            mismatch_score,
            gap_penalty,
        )
