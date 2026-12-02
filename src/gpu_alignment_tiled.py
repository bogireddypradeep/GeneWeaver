
"""
GeneWeaver - Tiled GPU Smith-Waterman Alignment.

Uses 16x16 OpenCL work-groups and tile-level anti-diagonal
scheduling. The original GPU implementation remains unchanged.
"""

import numpy as np
import pyopencl as cl

from src.alignment import AlignmentResult
from src.gpu_alignment import (
    _encode_sequence,
    _get_opencl_resources,
)
from src.sequence_validation import validate_dna_sequence


TILE_SIZE = 16


TILED_OPENCL_KERNEL = r"""
__kernel void smith_waterman_tile(
    __global const char *query,
    __global const char *reference,
    __global int *scores,
    __global uchar *traceback,
    const int query_length,
    const int reference_length,
    const int cols,
    const int tile_diagonal,
    const int tile_row_min,
    const int tile_size,
    const int match_score,
    const int mismatch_score,
    const int gap_penalty
) {
    int local_i = get_local_id(0);
    int local_j = get_local_id(1);

    int tile_row = tile_row_min + get_group_id(0);
    int tile_col = tile_diagonal - tile_row;

    int i = tile_row * tile_size + local_i + 1;
    int j = tile_col * tile_size + local_j + 1;

    /*
       All work-items execute every barrier.
       Cells are computed in local anti-diagonal order.
    */

    for (int diagonal = 0;
         diagonal < 2 * tile_size - 1;
         diagonal++) {

        if (local_i + local_j == diagonal &&
            i <= query_length &&
            j <= reference_length) {

            int q_base = (int)query[i - 1];
            int r_base = (int)reference[j - 1];

            int substitution = 0;

            if (q_base < 4 && r_base < 4) {
                substitution = (q_base == r_base)
                    ? match_score
                    : mismatch_score;
            }

            int diagonal_score =
                scores[(i - 1) * cols + (j - 1)]
                + substitution;

            int up_score =
                scores[(i - 1) * cols + j]
                + gap_penalty;

            int left_score =
                scores[i * cols + (j - 1)]
                + gap_penalty;

            int best = 0;

            if (diagonal_score > best) {
                best = diagonal_score;
            }

            if (up_score > best) {
                best = up_score;
            }

            if (left_score > best) {
                best = left_score;
            }

            int index = i * cols + j;

            scores[index] = best;

            if (best == 0) {
                traceback[index] = (uchar)0;
            } else if (best == diagonal_score) {
                traceback[index] = (uchar)1;
            } else if (best == up_score) {
                traceback[index] = (uchar)2;
            } else {
                traceback[index] = (uchar)3;
            }
        }

        barrier(CLK_GLOBAL_MEM_FENCE);
    }
}
"""


_TILED_PROGRAM = None


def _get_tiled_program(context):
    """Build and cache the tiled OpenCL program."""

    global _TILED_PROGRAM

    if _TILED_PROGRAM is None:
        _TILED_PROGRAM = cl.Program(
            context,
            TILED_OPENCL_KERNEL,
        ).build()

    return _TILED_PROGRAM


def smith_waterman_gpu_tiled(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """
    Perform tiled Smith-Waterman alignment on an OpenCL GPU.

    Tiles are scheduled in anti-diagonal order.
    Each work-group computes one tile using local barriers.
    """

    query = validate_dna_sequence(query, "Query")
    reference = validate_dna_sequence(reference, "Reference")

    cl, context, queue, _, device = _get_opencl_resources()

    query_length = len(query)
    reference_length = len(reference)

    query_codes = _encode_sequence(query)
    reference_codes = _encode_sequence(reference)

    rows = query_length + 1
    cols = reference_length + 1

    scores = np.zeros((rows, cols), dtype=np.int32)
    traceback = np.zeros((rows, cols), dtype=np.uint8)

    flags = cl.mem_flags

    query_buffer = cl.Buffer(
        context,
        flags.READ_ONLY | flags.COPY_HOST_PTR,
        hostbuf=query_codes,
    )

    reference_buffer = cl.Buffer(
        context,
        flags.READ_ONLY | flags.COPY_HOST_PTR,
        hostbuf=reference_codes,
    )

    score_buffer = cl.Buffer(
        context,
        flags.READ_WRITE | flags.COPY_HOST_PTR,
        hostbuf=scores,
    )

    traceback_buffer = cl.Buffer(
        context,
        flags.READ_WRITE | flags.COPY_HOST_PTR,
        hostbuf=traceback,
    )

    program = _get_tiled_program(context)
    kernel = cl.Kernel(program, "smith_waterman_tile")

    tile_rows = (query_length + TILE_SIZE - 1) // TILE_SIZE
    tile_cols = (reference_length + TILE_SIZE - 1) // TILE_SIZE

    # Process tile anti-diagonals in dependency order.
    for tile_diagonal in range(tile_rows + tile_cols - 1):

        tile_row_min = max(
            0,
            tile_diagonal - (tile_cols - 1),
        )

        tile_row_max = min(
            tile_rows - 1,
            tile_diagonal,
        )

        tile_count = tile_row_max - tile_row_min + 1

        global_size = (
            tile_count * TILE_SIZE,
            TILE_SIZE,
        )

        local_size = (
            TILE_SIZE,
            TILE_SIZE,
        )

        kernel(
            queue,
            global_size,
            local_size,
            query_buffer,
            reference_buffer,
            score_buffer,
            traceback_buffer,
            np.int32(query_length),
            np.int32(reference_length),
            np.int32(cols),
            np.int32(tile_diagonal),
            np.int32(tile_row_min),
            np.int32(TILE_SIZE),
            np.int32(match_score),
            np.int32(mismatch_score),
            np.int32(gap_penalty),
        )

    # Retrieve both completed matrices.
    cl.enqueue_copy(queue, scores, score_buffer)
    cl.enqueue_copy(queue, traceback, traceback_buffer)
    queue.finish()

    # Preserve CPU row-major first-maximum behavior.
    flat_index = int(np.argmax(scores))
    best_score = int(scores.flat[flat_index])

    if best_score == 0:
        best_i = 0
        best_j = 0
    else:
        best_i, best_j = divmod(flat_index, cols)

    # Reconstruct traceback on the CPU.
    i = best_i
    j = best_j

    aligned_query = []
    aligned_reference = []

    while i > 0 and j > 0:

        direction = traceback[i, j]

        if direction == 0:
            break

        if direction == 1:
            aligned_query.append(query[i - 1])
            aligned_reference.append(reference[j - 1])
            i -= 1
            j -= 1

        elif direction == 2:
            aligned_query.append(query[i - 1])
            aligned_reference.append("-")
            i -= 1

        elif direction == 3:
            aligned_query.append("-")
            aligned_reference.append(reference[j - 1])
            j -= 1

    aligned_query.reverse()
    aligned_reference.reverse()

    return AlignmentResult(
        score=best_score,
        aligned_query="".join(aligned_query),
        aligned_reference="".join(aligned_reference),
        query_start=i,
        query_end=best_i,
        reference_start=j,
        reference_end=best_j,
    )
