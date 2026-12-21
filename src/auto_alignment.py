
"""
GeneWeaver - Automatic CPU/GPU Smith-Waterman Dispatcher.

GPU support is optional for public CPU deployments.
The GPU module is imported only when GPU execution is requested.
"""

from src.alignment import AlignmentResult, smith_waterman


GPU_32_MIN_CELLS = 25_000_000
GPU_32_MIN_SHORTER_SEQUENCE = 2_500


def smith_waterman_gpu_tiled_32(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """
    Lazy wrapper for the GPU implementation.

    Keeps the GPU function available for testing and mocking
    without importing pyopencl during application startup.
    """

    from src.gpu_alignment_tiled_32 import (
        smith_waterman_gpu_tiled_32 as gpu_function,
    )

    return gpu_function(
        query,
        reference,
        match_score,
        mismatch_score,
        gap_penalty,
    )


def smith_waterman_auto(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """Automatically select CPU or GPU alignment."""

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

    except (ImportError, RuntimeError):
        return smith_waterman(
            query,
            reference,
            match_score,
            mismatch_score,
            gap_penalty,
        )
