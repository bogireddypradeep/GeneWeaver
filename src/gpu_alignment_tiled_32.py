
"""
GeneWeaver - Experimental 16x32 Tiled GPU Smith-Waterman.

Day 12 experiment:
- Uses 16x32 OpenCL work-groups (512 work-items).
- Computes tile scores using local memory.
- Schedules independent tiles along anti-diagonals.
- Uses deterministic two-stage GPU maximum reduction.
- Reuses GPU buffers between sequential calls.
- Preserves CPU traceback and tie-breaking behavior.

Experimental implementation. Does not replace the 16x16 baseline.
"""

import numpy as np
import pyopencl as cl

from src.alignment import AlignmentResult
from src.sequence_validation import validate_dna_sequence
from src.gpu_alignment import _get_opencl_resources


TILE_ROWS = 16
TILE_COLS = 32
REDUCTION_SIZE = 256


TILED_32_OPENCL_KERNEL = r"""
#define REDUCTION_SIZE 256
#define TILE_ROWS 16
#define TILE_COLS 32

__kernel void smith_waterman_tile_32(
    __global const int *query,
    __global const int *reference,
    __global int *scores,
    __global uchar *traceback,
    const int query_length,
    const int reference_length,
    const int cols,
    const int tile_diagonal,
    const int tile_row_min,
    const int match_score,
    const int mismatch_score,
    const int gap_penalty
)
{
    int local_i = get_local_id(0);
    int local_j = get_local_id(1);

    int tile_row = tile_row_min + get_group_id(0);
    int tile_col = tile_diagonal - tile_row;

    int row_base = tile_row * TILE_ROWS;
    int col_base = tile_col * TILE_COLS;

    int i = row_base + local_i + 1;
    int j = col_base + local_j + 1;

    __local int tile_scores[TILE_ROWS + 1][TILE_COLS + 1];

    /*
     * Load top boundary.
     */
    if (local_i == 0) {
        int boundary_j = col_base + local_j + 1;

        if (boundary_j <= reference_length) {
            tile_scores[0][local_j + 1] =
                scores[row_base * cols + boundary_j];
        } else {
            tile_scores[0][local_j + 1] = 0;
        }
    }

    /*
     * Load left boundary.
     */
    if (local_j == 0) {
        int boundary_i = row_base + local_i + 1;

        if (boundary_i <= query_length) {
            tile_scores[local_i + 1][0] =
                scores[boundary_i * cols + col_base];
        } else {
            tile_scores[local_i + 1][0] = 0;
        }
    }

    /*
     * Load top-left corner.
     */
    if (local_i == 0 && local_j == 0) {
        tile_scores[0][0] =
            scores[row_base * cols + col_base];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    /*
     * Compute the tile using local anti-diagonals.
     * All work-items participate in every barrier.
     */
    for (
        int diagonal = 0;
        diagonal < TILE_ROWS + TILE_COLS - 1;
        diagonal++
    ) {
        if (
            local_i + local_j == diagonal &&
            i <= query_length &&
            j <= reference_length
        ) {
            int q_base = query[i - 1];
            int r_base = reference[j - 1];

            int substitution = 0;

            if (q_base < 4 && r_base < 4) {
                substitution =
                    (q_base == r_base)
                    ? match_score
                    : mismatch_score;
            }

            int diagonal_score =
                tile_scores[local_i][local_j]
                + substitution;

            int up_score =
                tile_scores[local_i][local_j + 1]
                + gap_penalty;

            int left_score =
                tile_scores[local_i + 1][local_j]
                + gap_penalty;

            int best = 0;
            uchar direction = 0;

            /*
             * Preserve CPU tie priority:
             * diagonal > up > left.
             */
            if (diagonal_score > best) {
                best = diagonal_score;
                direction = 1;
            }

            if (up_score > best) {
                best = up_score;
                direction = 2;
            }

            if (left_score > best) {
                best = left_score;
                direction = 3;
            }

            tile_scores[local_i + 1][local_j + 1] = best;

            traceback[i * cols + j] = direction;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    /*
     * Publish completed tile scores.
     */
    if (i <= query_length && j <= reference_length) {
        scores[i * cols + j] =
            tile_scores[local_i + 1][local_j + 1];
    }
}


__kernel void reduce_score_partials_32(
    __global const int *scores,
    __global int2 *partial_results,
    const int total_cells
)
{
    int lid = get_local_id(0);

    int index =
        (int)(get_group_id(0) * REDUCTION_SIZE + lid);

    int best_score = (-2147483647 - 1);
    int best_index = 2147483647;

    if (index < total_cells) {
        best_score = scores[index];
        best_index = index;
    }

    __local int local_scores[REDUCTION_SIZE];
    __local int local_indices[REDUCTION_SIZE];

    local_scores[lid] = best_score;
    local_indices[lid] = best_index;

    barrier(CLK_LOCAL_MEM_FENCE);

    for (
        int stride = REDUCTION_SIZE / 2;
        stride > 0;
        stride >>= 1
    ) {
        if (lid < stride) {
            int other_score = local_scores[lid + stride];
            int other_index = local_indices[lid + stride];

            if (
                other_score > local_scores[lid] ||
                (
                    other_score == local_scores[lid] &&
                    other_index < local_indices[lid]
                )
            ) {
                local_scores[lid] = other_score;
                local_indices[lid] = other_index;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        partial_results[get_group_id(0)] =
            (int2)(local_scores[0], local_indices[0]);
    }
}


__kernel void reduce_final_result_32(
    __global const int2 *partial_results,
    const int partial_count,
    __global int2 *final_result
)
{
    int lid = get_local_id(0);

    int best_score = (-2147483647 - 1);
    int best_index = 2147483647;

    for (
        int i = lid;
        i < partial_count;
        i += REDUCTION_SIZE
    ) {
        int2 candidate = partial_results[i];

        if (
            candidate.x > best_score ||
            (
                candidate.x == best_score &&
                candidate.y < best_index
            )
        ) {
            best_score = candidate.x;
            best_index = candidate.y;
        }
    }

    __local int local_scores[REDUCTION_SIZE];
    __local int local_indices[REDUCTION_SIZE];

    local_scores[lid] = best_score;
    local_indices[lid] = best_index;

    barrier(CLK_LOCAL_MEM_FENCE);

    for (
        int stride = REDUCTION_SIZE / 2;
        stride > 0;
        stride >>= 1
    ) {
        if (lid < stride) {
            int other_score = local_scores[lid + stride];
            int other_index = local_indices[lid + stride];

            if (
                other_score > local_scores[lid] ||
                (
                    other_score == local_scores[lid] &&
                    other_index < local_indices[lid]
                )
            ) {
                local_scores[lid] = local_scores[lid + stride];
                local_indices[lid] = local_indices[lid + stride];
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        final_result[0] =
            (int2)(local_scores[0], local_indices[0]);
    }
}
"""


_TILED_32_PROGRAM = None
_TILED_32_BUFFER_CACHE = None


def _get_tiled_32_program(context):
    """Build and cache the experimental OpenCL program."""
    global _TILED_32_PROGRAM

    if _TILED_32_PROGRAM is None:
        _TILED_32_PROGRAM = cl.Program(
            context,
            TILED_32_OPENCL_KERNEL,
        ).build()

    return _TILED_32_PROGRAM


def _get_tiled_32_buffers(
    context,
    query_bytes,
    reference_bytes,
    score_bytes,
    traceback_bytes,
    partial_bytes,
    result_bytes,
):
    """Return reusable buffers for sequential experimental calls."""
    global _TILED_32_BUFFER_CACHE

    flags = cl.mem_flags

    if (
        _TILED_32_BUFFER_CACHE is None
        or _TILED_32_BUFFER_CACHE["context"] is not context
    ):
        _TILED_32_BUFFER_CACHE = {
            "context": context,
            "buffers": [None] * 6,
            "capacities": [0] * 6,
        }

    cache = _TILED_32_BUFFER_CACHE

    specifications = [
        (query_bytes, flags.READ_ONLY),
        (reference_bytes, flags.READ_ONLY),
        (score_bytes, flags.READ_WRITE),
        (traceback_bytes, flags.READ_WRITE),
        (partial_bytes, flags.READ_WRITE),
        (result_bytes, flags.READ_WRITE),
    ]

    for index, (required_size, buffer_flags) in enumerate(
        specifications
    ):
        if cache["capacities"][index] < required_size:
            cache["buffers"][index] = cl.Buffer(
                context,
                buffer_flags,
                size=required_size,
            )

            cache["capacities"][index] = required_size

    return tuple(cache["buffers"])


def smith_waterman_gpu_tiled_32(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """
    Perform experimental 16x32 tiled GPU Smith-Waterman alignment.
    """

    query = validate_dna_sequence(query, "Query")
    reference = validate_dna_sequence(reference, "Reference")

    if not query or not reference:
        from src.alignment import smith_waterman

        return smith_waterman(
            query,
            reference,
            match_score,
            mismatch_score,
            gap_penalty,
        )

    opencl, context, queue, _, _ = _get_opencl_resources()

    query_length = len(query)
    reference_length = len(reference)

    encoding = {
        "A": 0,
        "C": 1,
        "G": 2,
        "T": 3,
    }

    query_codes = np.array(
        [encoding.get(base, 4) for base in query],
        dtype=np.int32,
    )

    reference_codes = np.array(
        [encoding.get(base, 4) for base in reference],
        dtype=np.int32,
    )

    rows = query_length + 1
    cols = reference_length + 1
    total_cells = rows * cols

    if total_cells > np.iinfo(np.int32).max:
        raise ValueError(
            "Alignment matrix is too large for int32 indexing."
        )

    traceback = np.empty(
        (rows, cols),
        dtype=np.uint8,
    )

    score_bytes = total_cells * np.dtype(np.int32).itemsize
    traceback_bytes = traceback.nbytes

    partial_count = (
        total_cells + REDUCTION_SIZE - 1
    ) // REDUCTION_SIZE

    partial_bytes = (
        partial_count * 2 * np.dtype(np.int32).itemsize
    )

    result_bytes = 2 * np.dtype(np.int32).itemsize

    (
        query_buffer,
        reference_buffer,
        score_buffer,
        traceback_buffer,
        partial_buffer,
        result_buffer,
    ) = _get_tiled_32_buffers(
        context,
        query_codes.nbytes,
        reference_codes.nbytes,
        score_bytes,
        traceback_bytes,
        partial_bytes,
        result_bytes,
    )

    opencl.enqueue_copy(
        queue,
        query_buffer,
        query_codes,
    )

    opencl.enqueue_copy(
        queue,
        reference_buffer,
        reference_codes,
    )

    opencl.enqueue_fill_buffer(
        queue,
        score_buffer,
        np.int32(0),
        0,
        score_bytes,
    )

    opencl.enqueue_fill_buffer(
        queue,
        traceback_buffer,
        np.uint8(0),
        0,
        traceback_bytes,
    )

    program = _get_tiled_32_program(context)

    kernel = cl.Kernel(
        program,
        "smith_waterman_tile_32",
    )

    tile_rows = (
        query_length + TILE_ROWS - 1
    ) // TILE_ROWS

    tile_cols = (
        reference_length + TILE_COLS - 1
    ) // TILE_COLS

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

        kernel.set_args(
            query_buffer,
            reference_buffer,
            score_buffer,
            traceback_buffer,
            np.int32(query_length),
            np.int32(reference_length),
            np.int32(cols),
            np.int32(tile_diagonal),
            np.int32(tile_row_min),
            np.int32(match_score),
            np.int32(mismatch_score),
            np.int32(gap_penalty),
        )

        global_size = (
            tile_count * TILE_ROWS,
            TILE_COLS,
        )

        local_size = (
            TILE_ROWS,
            TILE_COLS,
        )

        opencl.enqueue_nd_range_kernel(
            queue,
            kernel,
            global_size,
            local_size,
        )

    partial_kernel = cl.Kernel(
        program,
        "reduce_score_partials_32",
    )

    partial_kernel.set_args(
        score_buffer,
        partial_buffer,
        np.int32(total_cells),
    )

    opencl.enqueue_nd_range_kernel(
        queue,
        partial_kernel,
        (partial_count * REDUCTION_SIZE,),
        (REDUCTION_SIZE,),
    )

    final_kernel = cl.Kernel(
        program,
        "reduce_final_result_32",
    )

    final_kernel.set_args(
        partial_buffer,
        np.int32(partial_count),
        result_buffer,
    )

    opencl.enqueue_nd_range_kernel(
        queue,
        final_kernel,
        (REDUCTION_SIZE,),
        (REDUCTION_SIZE,),
    )

    result_pair = np.empty(2, dtype=np.int32)

    opencl.enqueue_copy(
        queue,
        result_pair,
        result_buffer,
    )

    opencl.enqueue_copy(
        queue,
        traceback,
        traceback_buffer,
    )

    queue.finish()

    max_score = int(result_pair[0])
    flat_index = int(result_pair[1])

    if max_score == 0:
        return AlignmentResult(
            score=0,
            aligned_query="",
            aligned_reference="",
            query_start=0,
            query_end=0,
            reference_start=0,
            reference_end=0,
        )

    max_i, max_j = divmod(flat_index, cols)

    aligned_query = []
    aligned_reference = []

    i = max_i
    j = max_j

    while i > 0 and j > 0:
        direction = int(traceback[i, j])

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

        else:
            break

    aligned_query.reverse()
    aligned_reference.reverse()

    return AlignmentResult(
        score=max_score,
        aligned_query="".join(aligned_query),
        aligned_reference="".join(aligned_reference),
        query_start=i,
        query_end=max_i,
        reference_start=j,
        reference_end=max_j,
    )
