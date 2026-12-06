
"""
GeneWeaver - GPU Performance Stage Profiler.

Day 12:
- Measures CPU preparation.
- Measures host-to-device transfers.
- Measures GPU buffer initialization.
- Measures tiled GPU kernel execution.
- Measures both GPU reduction kernels.
- Measures device-to-host transfers.
- Measures CPU traceback reconstruction.
- Verifies GPU results against the CPU reference.
"""

import statistics
import time

import numpy as np
import pyopencl as cl

from src.alignment import smith_waterman
from src.gpu_alignment import _get_opencl_resources
from src.gpu_alignment_tiled import (
    TILE_SIZE,
    REDUCTION_SIZE,
    _get_tiled_program,
    _get_tiled_buffers,
)
from src.sequence_validation import validate_dna_sequence


MATCH_SCORE = 2
MISMATCH_SCORE = -1
GAP_PENALTY = -2

TRIALS = 5
SEQUENCE_LENGTHS = [100, 250, 500, 1000, 2000]


def encode_sequence(sequence):
    """Encode DNA bases using GeneWeaver's GPU representation."""

    encoding = {
        "A": 0,
        "C": 1,
        "G": 2,
        "T": 3,
    }

    return np.asarray(
        [encoding.get(base, 4) for base in sequence],
        dtype=np.int32,
    )


def event_time_ms(event):
    """Return OpenCL event execution duration in milliseconds."""

    event.wait()

    return (
        event.profile.end - event.profile.start
    ) / 1_000_000


def median(values):
    """Return the median of measured values."""

    return statistics.median(values)


def reconstruct_alignment(
    traceback,
    flat_index,
    cols,
    query,
    reference,
):
    """Reconstruct the local alignment from the GPU traceback matrix."""

    best_i = flat_index // cols
    best_j = flat_index % cols

    aligned_query = []
    aligned_reference = []

    i = best_i
    j = best_j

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
            raise RuntimeError(
                f"Invalid traceback direction: {direction}"
            )

    aligned_query.reverse()
    aligned_reference.reverse()

    return (
        "".join(aligned_query),
        "".join(aligned_reference),
    )


def profile_one_run(
    query,
    reference,
    profiling_queue,
    context,
    device,
):
    """Profile one complete tiled GPU execution."""

    query_start = time.perf_counter()

    query = validate_dna_sequence(query)
    reference = validate_dna_sequence(reference)

    query_encoded = encode_sequence(query)
    reference_encoded = encode_sequence(reference)

    query_length = len(query)
    reference_length = len(reference)

    rows = query_length + 1
    cols = reference_length + 1

    total_cells = rows * cols

    traceback = np.empty(
        (rows, cols),
        dtype=np.uint8,
    )

    partial_count = (
        total_cells + REDUCTION_SIZE - 1
    ) // REDUCTION_SIZE

    partial_bytes = (
        partial_count
        * 2
        * np.dtype(np.int32).itemsize
    )

    result_bytes = (
        2 * np.dtype(np.int32).itemsize
    )

    preparation_ms = (
        time.perf_counter() - query_start
    ) * 1000

    (
        query_buffer,
        reference_buffer,
        score_buffer,
        traceback_buffer,
        partial_buffer,
        result_buffer,
    ) = _get_tiled_buffers(
        context,
        query_encoded.nbytes,
        reference_encoded.nbytes,
        total_cells * np.dtype(np.int32).itemsize,
        traceback.nbytes,
        partial_bytes,
        result_bytes,
    )

    program = _get_tiled_program(context)

    tile_kernel = cl.Kernel(
        program,
        "smith_waterman_tile",
    )

    partial_kernel = cl.Kernel(
        program,
        "reduce_score_partials",
    )

    final_kernel = cl.Kernel(
        program,
        "reduce_final_result",
    )

    h2d_events = []
    fill_events = []
    kernel_events = []
    d2h_events = []

    total_start = time.perf_counter()

    # Host-to-device transfers.
    h2d_events.append(
        cl.enqueue_copy(
            profiling_queue,
            query_buffer,
            query_encoded,
            is_blocking=False,
        )
    )

    h2d_events.append(
        cl.enqueue_copy(
            profiling_queue,
            reference_buffer,
            reference_encoded,
            is_blocking=False,
        )
    )

    # Reset GPU matrices.
    fill_events.append(
        cl.enqueue_fill_buffer(
            profiling_queue,
            score_buffer,
            np.int32(0),
            0,
            total_cells * np.dtype(np.int32).itemsize,
        )
    )

    fill_events.append(
        cl.enqueue_fill_buffer(
            profiling_queue,
            traceback_buffer,
            np.uint8(0),
            0,
            traceback.nbytes,
        )
    )

    # Process tile anti-diagonals.
    tile_rows = (
        query_length + TILE_SIZE - 1
    ) // TILE_SIZE

    tile_cols = (
        reference_length + TILE_SIZE - 1
    ) // TILE_SIZE

    for tile_diagonal in range(
        tile_rows + tile_cols - 1
    ):
        tile_row_min = max(
            0,
            tile_diagonal - (tile_cols - 1),
        )

        tile_row_max = min(
            tile_rows - 1,
            tile_diagonal,
        )

        tile_count = (
            tile_row_max - tile_row_min + 1
        )

        tile_kernel.set_args(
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
            np.int32(MATCH_SCORE),
            np.int32(MISMATCH_SCORE),
            np.int32(GAP_PENALTY),
        )

        global_size = (
            tile_count * TILE_SIZE,
            TILE_SIZE,
        )

        local_size = (
            TILE_SIZE,
            TILE_SIZE,
        )

        kernel_events.append(
            cl.enqueue_nd_range_kernel(
                profiling_queue,
                tile_kernel,
                global_size,
                local_size,
            )
        )

    # First GPU reduction.
    partial_kernel.set_args(
        score_buffer,
        partial_buffer,
        np.int32(total_cells),
    )

    kernel_events.append(
        cl.enqueue_nd_range_kernel(
            profiling_queue,
            partial_kernel,
            (partial_count * REDUCTION_SIZE,),
            (REDUCTION_SIZE,),
        )
    )

    # Final GPU reduction.
    final_kernel.set_args(
        partial_buffer,
        np.int32(partial_count),
        result_buffer,
    )

    kernel_events.append(
        cl.enqueue_nd_range_kernel(
            profiling_queue,
            final_kernel,
            (REDUCTION_SIZE,),
            (REDUCTION_SIZE,),
        )
    )

    # Download only the final score/index pair and traceback.
    result_pair = np.empty(
        2,
        dtype=np.int32,
    )

    d2h_events.append(
        cl.enqueue_copy(
            profiling_queue,
            result_pair,
            result_buffer,
            is_blocking=False,
        )
    )

    d2h_events.append(
        cl.enqueue_copy(
            profiling_queue,
            traceback,
            traceback_buffer,
            is_blocking=False,
        )
    )

    profiling_queue.finish()

    total_ms = (
        time.perf_counter() - total_start
    ) * 1000

    h2d_ms = sum(
        event_time_ms(event)
        for event in h2d_events
    )

    fill_ms = sum(
        event_time_ms(event)
        for event in fill_events
    )

    kernel_ms = sum(
        event_time_ms(event)
        for event in kernel_events
    )

    d2h_ms = sum(
        event_time_ms(event)
        for event in d2h_events
    )

    if kernel_events:
        first_start = kernel_events[0].profile.start
        last_end = kernel_events[-1].profile.end

        kernel_span_ms = (
            last_end - first_start
        ) / 1_000_000
    else:
        kernel_span_ms = 0.0

    # Reconstruct alignment on the CPU.
    max_score = int(result_pair[0])
    flat_index = int(result_pair[1])

    cpu_start = time.perf_counter()

    if max_score > 0:
        aligned_query, aligned_reference = (
            reconstruct_alignment(
                traceback,
                flat_index,
                cols,
                query,
                reference,
            )
        )
    else:
        aligned_query = ""
        aligned_reference = ""

    reconstruction_ms = (
        time.perf_counter() - cpu_start
    ) * 1000

    return {
        "preparation_ms": preparation_ms,
        "h2d_ms": h2d_ms,
        "fill_ms": fill_ms,
        "kernel_ms": kernel_ms,
        "kernel_span_ms": kernel_span_ms,
        "d2h_ms": d2h_ms,
        "reconstruction_ms": reconstruction_ms,
        "total_ms": total_ms,
        "kernel_launches": len(kernel_events),
        "score": max_score,
        "aligned_query": aligned_query,
        "aligned_reference": aligned_reference,
    }


def make_sequences(length):
    """Generate deterministic DNA sequences with approximately 10% mutations."""

    rng = np.random.default_rng(42 + length)

    bases = np.array(
        ["A", "C", "G", "T"]
    )

    query = rng.choice(
        bases,
        size=length,
    )

    reference = query.copy()

    mutation_count = max(
        1,
        length // 10,
    )

    positions = rng.choice(
        length,
        size=mutation_count,
        replace=False,
    )

    for position in positions:
        alternatives = bases[
            bases != reference[position]
        ]

        reference[position] = rng.choice(
            alternatives
        )

    return (
        "".join(query),
        "".join(reference),
    )


def main():
    print(
        "GeneWeaver - Day 12 GPU Performance Profiling"
    )
    print("=" * 78)

    opencl, context, _, _, device = (
        _get_opencl_resources()
    )

    profiling_queue = opencl.CommandQueue(
        context,
        device=device,
        properties=(
            opencl.command_queue_properties.PROFILING_ENABLE
        ),
    )

    print(f"GPU: {device.name}")
    print(f"OpenCL: {device.version}")

    print(
        "Profiling queue enabled:",
        bool(
            profiling_queue.properties
            & opencl.command_queue_properties.PROFILING_ENABLE
        ),
    )

    _get_tiled_program(context)

    print("\nWarming up GPU...")

    warm_query, warm_reference = make_sequences(100)

    profile_one_run(
        warm_query,
        warm_reference,
        profiling_queue,
        context,
        device,
    )

    print("Warmup complete.")

    headers = [
        "Length",
        "Prepare",
        "H2D",
        "Buffer",
        "Kernels",
        "K-span",
        "D2H",
        "Traceback",
        "Total",
        "Launches",
    ]

    print(
        "\nStage timings (median of",
        TRIALS,
        "runs)",
    )

    print(
        f"{headers[0]:>8}"
        f"{headers[1]:>10}"
        f"{headers[2]:>9}"
        f"{headers[3]:>9}"
        f"{headers[4]:>10}"
        f"{headers[5]:>9}"
        f"{headers[6]:>9}"
        f"{headers[7]:>11}"
        f"{headers[8]:>9}"
        f"{headers[9]:>10}"
    )

    print("-" * 104)

    for length in SEQUENCE_LENGTHS:
        query, reference = make_sequences(length)

        cpu_result = smith_waterman(
            query,
            reference,
        )

        measurements = []

        for _ in range(TRIALS):
            result = profile_one_run(
                query,
                reference,
                profiling_queue,
                context,
                device,
            )

            assert (
                result["score"] == cpu_result.score
            ), (
                f"Score mismatch at length {length}: "
                f"GPU={result['score']}, "
                f"CPU={cpu_result.score}"
            )

            assert (
                result["aligned_query"]
                == cpu_result.aligned_query
            ), (
                f"Query alignment mismatch at length {length}"
            )

            assert (
                result["aligned_reference"]
                == cpu_result.aligned_reference
            ), (
                f"Reference alignment mismatch at length {length}"
            )

            measurements.append(result)

        keys = [
            "preparation_ms",
            "h2d_ms",
            "fill_ms",
            "kernel_ms",
            "kernel_span_ms",
            "d2h_ms",
            "reconstruction_ms",
            "total_ms",
        ]

        values = {
            key: median(
                [item[key] for item in measurements]
            )
            for key in keys
        }

        launches = measurements[-1][
            "kernel_launches"
        ]

        print(
            f"{length:>8}"
            f"{values['preparation_ms']:>10.3f}"
            f"{values['h2d_ms']:>9.3f}"
            f"{values['fill_ms']:>9.3f}"
            f"{values['kernel_ms']:>10.3f}"
            f"{values['kernel_span_ms']:>9.3f}"
            f"{values['d2h_ms']:>9.3f}"
            f"{values['reconstruction_ms']:>11.3f}"
            f"{values['total_ms']:>9.3f}"
            f"{launches:>10}"
        )

    print("-" * 104)

    print(
        "All GPU alignment results matched the CPU reference."
    )

    profiling_queue.finish()


if __name__ == "__main__":
    main()
