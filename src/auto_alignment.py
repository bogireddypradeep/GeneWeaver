
"""
GeneWeaver - Automatic CPU/GPU Smith-Waterman Dispatcher.

Selects CPU or experimental GPU 16x32 alignment based
on the alignment matrix size.

The initial threshold is based on Day 14 benchmarks
on Intel Iris Xe hardware and is provisional.
"""

from src.alignment import AlignmentResult, smith_waterman
from src.gpu_alignment_tiled_32 import smith_waterman_gpu_tiled_32


# Initial threshold based on approximately 3500 x 3500
# sequence benchmarks from Day 14.
# This threshold is hardware-specific and provisional.
GPU_32_MIN_CELLS = 12_257_001


def smith_waterman_auto(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """
    Automatically select CPU or GPU 16x32 alignment.

    Small matrices use the optimized CPU implementation.
    Large matrices attempt the experimental GPU 16x32 implementation.

    If GPU initialization or execution fails with RuntimeError,
    the CPU implementation is used as a fallback.
    """

    matrix_cells = (
        (len(query) + 1) * (len(reference) + 1)
    )

    if matrix_cells < GPU_32_MIN_CELLS:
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
