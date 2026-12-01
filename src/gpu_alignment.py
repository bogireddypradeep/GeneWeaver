
"""
GeneWeaver - GPU-Accelerated Smith-Waterman Alignment

OpenCL implementation using anti-diagonal wavefront parallelization.

The CPU implementation remains the reference implementation.
GPU results are reconstructed and returned using the same
AlignmentResult structure.
"""

import numpy as np

from src.alignment import AlignmentResult, BASE_ENCODING
from src.sequence_validation import validate_dna_sequence


_OPENCL_RESOURCES = None


OPENCL_KERNEL = r"""
__kernel void smith_waterman_diagonal(
    __global const char *query,
    __global const char *reference,
    __global int *scores,
    __global uchar *traceback,
    const int query_length,
    const int reference_length,
    const int cols,
    const int diagonal,
    const int i_min,
    const int count,
    const int match_score,
    const int mismatch_score,
    const int gap_penalty
) {
    int k = get_global_id(0);

    if (k >= count) {
        return;
    }

    int i = i_min + k;
    int j = diagonal - i;

    if (i < 1 || i > query_length ||
        j < 1 || j > reference_length) {
        return;
    }

    int q_base = (int)query[i - 1];
    int r_base = (int)reference[j - 1];

    int substitution = 0;

    if (q_base < 4 && r_base < 4) {
        if (q_base == r_base) {
            substitution = match_score;
        } else {
            substitution = mismatch_score;
        }
    }

    int diagonal_score =
        scores[(i - 1) * cols + (j - 1)] + substitution;

    int up_score =
        scores[(i - 1) * cols + j] + gap_penalty;

    int left_score =
        scores[i * cols + (j - 1)] + gap_penalty;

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

    // Preserve CPU tie-breaking:
    // diagonal > up > left.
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
"""


def _get_opencl_resources():
    """Initialize and cache the OpenCL GPU resources."""

    global _OPENCL_RESOURCES

    if _OPENCL_RESOURCES is not None:
        return _OPENCL_RESOURCES

    try:
        import pyopencl as cl
    except ImportError as exc:
        raise RuntimeError(
            "PyOpenCL is not installed. Install it with: "
            "python -m pip install pyopencl"
        ) from exc

    try:
        platforms = cl.get_platforms()

        gpu_devices = []

        for platform in platforms:
            devices = platform.get_devices(
                device_type=cl.device_type.GPU
            )
            gpu_devices.extend(devices)

        if not gpu_devices:
            raise RuntimeError(
                "No OpenCL GPU device was detected."
            )

        device = gpu_devices[0]

        context = cl.Context([device])

        # The default command queue is in-order.
        queue = cl.CommandQueue(context)

        program = cl.Program(
            context,
            OPENCL_KERNEL
        ).build()

        _OPENCL_RESOURCES = (
            cl,
            context,
            queue,
            program,
            device,
        )

        return _OPENCL_RESOURCES

    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"OpenCL GPU initialization failed: {exc}"
        ) from exc


def _encode_sequence(sequence: str) -> np.ndarray:
    """Encode canonical bases as 0-3 and ambiguous bases as 4."""

    return np.fromiter(
        (BASE_ENCODING.get(base, 4) for base in sequence),
        dtype=np.int8,
        count=len(sequence),
    )


def smith_waterman_gpu(
    query: str,
    reference: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> AlignmentResult:
    """
    Perform Smith-Waterman local alignment on an OpenCL GPU.

    Dynamic programming cells are calculated in anti-diagonal
    order. Each anti-diagonal is a separate kernel launch to
    ensure dependencies from the previous diagonal are complete.

    Args:
        query: Query DNA sequence.
        reference: Reference DNA sequence.
        match_score: Score for identical canonical bases.
        mismatch_score: Penalty for different canonical bases.
        gap_penalty: Penalty for insertion or deletion.

    Returns:
        AlignmentResult containing the score and aligned sequences.

    Raises:
        TypeError: If an input sequence is not a string.
        ValueError: If an input sequence is empty or invalid.
        RuntimeError: If OpenCL GPU execution is unavailable.
    """

    query = validate_dna_sequence(query, "Query")
    reference = validate_dna_sequence(reference, "Reference")

    cl, context, queue, program, device = (
        _get_opencl_resources()
    )

    query_codes = _encode_sequence(query)
    reference_codes = _encode_sequence(reference)

    rows = len(query) + 1
    cols = len(reference) + 1

    # Full matrices are used initially for correctness.
    scores = np.zeros(
        (rows, cols),
        dtype=np.int32,
    )

    traceback = np.zeros(
        (rows, cols),
        dtype=np.uint8,
    )

    memory_flags = cl.mem_flags

    query_buffer = cl.Buffer(
        context,
        memory_flags.READ_ONLY | memory_flags.COPY_HOST_PTR,
        hostbuf=query_codes,
    )

    reference_buffer = cl.Buffer(
        context,
        memory_flags.READ_ONLY | memory_flags.COPY_HOST_PTR,
        hostbuf=reference_codes,
    )

    score_buffer = cl.Buffer(
        context,
        memory_flags.READ_WRITE | memory_flags.COPY_HOST_PTR,
        hostbuf=scores,
    )

    traceback_buffer = cl.Buffer(
        context,
        memory_flags.READ_WRITE | memory_flags.COPY_HOST_PTR,
        hostbuf=traceback,
    )

    # Create one reusable kernel instance.
    kernel = cl.Kernel(program, "smith_waterman_diagonal")

    query_length = len(query)
    reference_length = len(reference)

    # Process cells along successive anti-diagonals.
    for diagonal in range(
        2,
        query_length + reference_length + 1,
    ):

        i_min = max(1, diagonal - reference_length)
        i_max = min(query_length, diagonal - 1)

        count = i_max - i_min + 1

        if count <= 0:
            continue

        kernel(
            queue,
            (count,),
            None,
            query_buffer,
            reference_buffer,
            score_buffer,
            traceback_buffer,
            np.int32(query_length),
            np.int32(reference_length),
            np.int32(cols),
            np.int32(diagonal),
            np.int32(i_min),
            np.int32(count),
            np.int32(match_score),
            np.int32(mismatch_score),
            np.int32(gap_penalty),
        )

    # Copy the completed matrices back to host memory.
    cl.enqueue_copy(
        queue,
        scores,
        score_buffer,
    ).wait()

    cl.enqueue_copy(
        queue,
        traceback,
        traceback_buffer,
    ).wait()

    # Find the first maximum in row-major order.
    flat_index = int(np.argmax(scores))

    best_score = int(scores.flat[flat_index])

    if best_score == 0:
        best_i = 0
        best_j = 0
    else:
        best_i, best_j = divmod(flat_index, cols)

    # Reconstruct the alignment on the CPU.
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
