"""
GeneWeaver - Tiled GPU Smith-Waterman Alignment.

Uses 16x16 OpenCL work-groups and tile-level anti-diagonal
scheduling.

Day 9 optimization:
- Reuses OpenCL device buffers between sequential calls.
- Avoids repeated GPU buffer allocations.
- Uses explicit host-to-device transfers.
- Resets score and traceback buffers on the GPU.
- Batches independent tiles into one kernel launch.
"""

import numpy as np
import pyopencl as cl

from src.alignment import AlignmentResult
from src.sequence_validation import validate_dna_sequence
from src.gpu_alignment import _get_opencl_resources


TILE_SIZE = 16


TILED_OPENCL_KERNEL = r"""
__kernel void smith_waterman_tile(
    __global const int *query,
    __global const int *reference,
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
)
{
    int local_i = get_local_id(0);
    int local_j = get_local_id(1);

    int tile_row = tile_row_min + get_group_id(0);
    int tile_col = tile_diagonal - tile_row;

    int i = tile_row * tile_size + local_i + 1;
    int j = tile_col * tile_size + local_j + 1;

    for (int diagonal = 0;
         diagonal < 2 * tile_size - 1;
         diagonal++) {

        if (local_i + local_j == diagonal &&
            i <= query_length &&
            j <= reference_length) {

            int q_base = query[i - 1];
            int r_base = reference[j - 1];

            int substitution = 0;

            // Only canonical DNA bases receive match/mismatch scores.
            // Comparisons involving ambiguous bases score zero.
            if (q_base < 4 && r_base < 4) {
                if (q_base == r_base) {
                    substitution = match_score;
                } else {
                    substitution = mismatch_score;
                }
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
            uchar direction = 0;

            // Preserve CPU tie priority: diagonal > up > left.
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

            int index = i * cols + j;

            scores[index] = best;
            traceback[index] = direction;
        }

        barrier(CLK_GLOBAL_MEM_FENCE);
    }
}
"""


_TILED_PROGRAM = None
_TILED_BUFFER_CACHE = None


def _get_tiled_program(context):
    """Build and cache the tiled OpenCL program."""

    global _TILED_PROGRAM

    if _TILED_PROGRAM is None:
        _TILED_PROGRAM = cl.Program(
            context,
            TILED_OPENCL_KERNEL,
        ).build()

    return _TILED_PROGRAM


def _get_tiled_buffers(
    context,
    query_bytes,
    reference_bytes,
    score_bytes,
    traceback_bytes,
):
    """
    Return reusable GPU buffers.

    Buffers are reallocated only when the context changes
    or a requested buffer exceeds its cached capacity.

    Intended for sequential calls, not concurrent calls.
    """

    global _TILED_BUFFER_CACHE

    flags = cl.mem_flags

    if (
        _TILED_BUFFER_CACHE is None
        or _TILED_BUFFER_CACHE["context"] is not context
    ):
        _TILED_BUFFER_CACHE = {
            "context": context,
            "query_buffer": None,
            "reference_buffer": None,
            "score_buffer": None,
            "traceback_buffer": None,
            "query_capacity": 0,
            "reference_capacity": 0,
            "score_capacity": 0,
            "traceback_capacity": 0,
        }

    cache = _TILED_BUFFER_CACHE

    buffer_specs = [
        (
            "query_buffer",
            "query_capacity",
            query_bytes,
            flags.READ_ONLY,
        ),
        (
            "reference_buffer",
            "reference_capacity",
            reference_bytes,
            flags.READ_ONLY,
        ),
        (
            "score_buffer",
            "score_capacity",
            score_bytes,
            flags.READ_WRITE,
        ),
        (
            "traceback_buffer",
            "traceback_capacity",
            traceback_bytes,
            flags.READ_WRITE,
        ),
    ]

    for buffer_name, capacity_name, required_size, buffer_flags in buffer_specs:
        if cache[capacity_name] < required_size:
            cache[buffer_name] = cl.Buffer(
                context,
                buffer_flags,
                size=required_size,
            )
            cache[capacity_name] = required_size

    return (
        cache["query_buffer"],
        cache["reference_buffer"],
        cache["score_buffer"],
        cache["traceback_buffer"],
    )


def smith_waterman_gpu_tiled(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """
    Perform tiled Smith-Waterman alignment on an OpenCL GPU.

    Reuses GPU buffers between sequential calls and batches
    independent tiles into one kernel launch per tile diagonal.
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

    opencl, context, queue, _, device = _get_opencl_resources()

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

    scores = np.empty(
        (rows, cols),
        dtype=np.int32,
    )

    traceback = np.empty(
        (rows, cols),
        dtype=np.uint8,
    )

    query_bytes = query_codes.nbytes
    reference_bytes = reference_codes.nbytes
    score_bytes = scores.nbytes
    traceback_bytes = traceback.nbytes

    (
        query_buffer,
        reference_buffer,
        score_buffer,
        traceback_buffer,
    ) = _get_tiled_buffers(
        context,
        query_bytes,
        reference_bytes,
        score_bytes,
        traceback_bytes,
    )

    # Transfer input sequences to the GPU.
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

    # Reset the active portions of the GPU matrices.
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

    program = _get_tiled_program(context)
    kernel = cl.Kernel(program, "smith_waterman_tile")

    tile_rows = (
        query_length + TILE_SIZE - 1
    ) // TILE_SIZE

    tile_cols = (
        reference_length + TILE_SIZE - 1
    ) // TILE_SIZE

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
            np.int32(TILE_SIZE),
            np.int32(match_score),
            np.int32(mismatch_score),
            np.int32(gap_penalty),
        )

        global_size = (
            tile_count * TILE_SIZE,
            TILE_SIZE,
        )

        local_size = (
            TILE_SIZE,
            TILE_SIZE,
        )

        opencl.enqueue_nd_range_kernel(
            queue,
            kernel,
            global_size,
            local_size,
        )

    # Copy completed matrices back to the host.
    opencl.enqueue_copy(
        queue,
        scores,
        score_buffer,
    )

    opencl.enqueue_copy(
        queue,
        traceback,
        traceback_buffer,
    )

    queue.finish()

    max_score = int(np.max(scores))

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

    # Preserve CPU row-major first-maximum behavior.
    flat_index = int(np.argmax(scores))
    max_i, max_j = divmod(flat_index, cols)

    aligned_query = []
    aligned_reference = []

    i = max_i
    j = max_j

    # Reconstruct traceback on the CPU.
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