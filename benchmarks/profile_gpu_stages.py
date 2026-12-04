
"""
GeneWeaver - GPU Performance Stage Profiler.

Day 10:
- Measures host-to-device transfers.
- Measures GPU buffer initialization.
- Measures tiled GPU kernel execution.
- Measures device-to-host transfers.
- Reports kernel launch count and CPU preparation time.
- Uses a separate profiling-enabled OpenCL queue.
- Does not modify production GPU implementations.
"""

import statistics
import time

import numpy as np
import pyopencl as cl

from src.alignment import smith_waterman
from src.gpu_alignment import _get_opencl_resources
from src.gpu_alignment_tiled import (
    TILE_SIZE,
    TILED_OPENCL_KERNEL,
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
    return (event.profile.end - event.profile.start) / 1_000_000


def median(values):
    return statistics.median(values)


def profile_one_run(query, reference, profiling_queue, context, device):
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

    scores = np.zeros((rows, cols), dtype=np.int32)
    traceback = np.zeros((rows, cols), dtype=np.uint8)

    preparation_ms = (
        time.perf_counter() - query_start
    ) * 1000

    query_buffer, reference_buffer, score_buffer, traceback_buffer = (
    _get_tiled_buffers(
        context,
        query_encoded.nbytes,
        reference_encoded.nbytes,
        scores.nbytes,
        traceback.nbytes,
    )
)

    program = _get_tiled_program(context)
    kernel = cl.Kernel(program, "smith_waterman_tile")

    h2d_events = []
    fill_events = []
    kernel_events = []
    d2h_events = []

    total_start = time.perf_counter()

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

    fill_events.append(
        cl.enqueue_fill_buffer(
            profiling_queue,
            score_buffer,
            np.int32(0),
            0,
            scores.nbytes,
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

    tile_rows = (query_length + TILE_SIZE - 1) // TILE_SIZE
    tile_cols = (reference_length + TILE_SIZE - 1) // TILE_SIZE

    for tile_diagonal in range(tile_rows + tile_cols - 1):
        start_row = max(0, tile_diagonal - tile_cols + 1)
        end_row = min(tile_diagonal, tile_rows - 1)

        tile_count = end_row - start_row + 1

        if tile_count <= 0:
            continue

        global_size = (
            tile_count * TILE_SIZE,
            TILE_SIZE,
        )

        local_size = (
            TILE_SIZE,
            TILE_SIZE,
        )
        kernel.set_args(
            query_buffer,
            reference_buffer,
            score_buffer,
            traceback_buffer,
            np.int32(query_length),
            np.int32(reference_length),
            np.int32(cols),
            np.int32(tile_diagonal),
            np.int32(start_row),
            np.int32(TILE_SIZE),
            np.int32(MATCH_SCORE),
            np.int32(MISMATCH_SCORE),
            np.int32(GAP_PENALTY),
        )

        kernel_events.append(
            cl.enqueue_nd_range_kernel(
                profiling_queue,
                kernel,
                global_size,
                local_size,
            )
        )

    d2h_events.append(
        cl.enqueue_copy(
            profiling_queue,
            scores,
            score_buffer,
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

    total_ms = (time.perf_counter() - total_start) * 1000

    h2d_ms = sum(event_time_ms(e) for e in h2d_events)
    fill_ms = sum(event_time_ms(e) for e in fill_events)
    kernel_ms = sum(event_time_ms(e) for e in kernel_events)
    d2h_ms = sum(event_time_ms(e) for e in d2h_events)

    if kernel_events:
        first_start = kernel_events[0].profile.start
        last_end = kernel_events[-1].profile.end
        kernel_span_ms = (last_end - first_start) / 1_000_000
    else:
        kernel_span_ms = 0.0

    cpu_start = time.perf_counter()

    best_score = int(np.max(scores))
    best_positions = np.argwhere(scores == best_score)

    if len(best_positions):
        best_i, best_j = map(int, best_positions[0])
    else:
        best_i, best_j = 0, 0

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
                f"Unexpected traceback direction: {direction}"
            )

    aligned_query.reverse()
    aligned_reference.reverse()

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
        "score": best_score,
        "aligned_query": "".join(aligned_query),
        "aligned_reference": "".join(aligned_reference),
    }


def make_sequences(length):
    """Create deterministic DNA sequences with 10% mutations."""
    rng = np.random.default_rng(42 + length)

    bases = np.array(list("ACGT"))

    query = "".join(rng.choice(bases, size=length))

    reference = list(query)

    mutation_count = max(1, length // 10)

    positions = rng.choice(
        length,
        size=mutation_count,
        replace=False,
    )

    for position in positions:
        alternatives = [base for base in "ACGT" if base != reference[position]]
        reference[position] = rng.choice(alternatives)

    return query, "".join(reference)


def main():
    print("GeneWeaver - Day 10 GPU Performance Profiling")
    print("=" * 78)

    clx, context, _, _, device = _get_opencl_resources()

    profiling_queue = clx.CommandQueue(
        context,
        device=device,
        properties=clx.command_queue_properties.PROFILING_ENABLE,
    )

    print("GPU:", device.name)
    print("OpenCL:", device.version)
    print("Driver:", device.driver_version)
    print("Profiling queue enabled:", bool(
        profiling_queue.properties
        & clx.command_queue_properties.PROFILING_ENABLE
    ))

    # Compile the tiled program before measurements.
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

    print("\nStage timings (median of", TRIALS, "runs)")
    print("-" * 112)

    print(
        f"{'Length':>7} "
        f"{'Prepare':>10} "
        f"{'H2D':>10} "
        f"{'Buffer':>10} "
        f"{'Kernel':>10} "
        f"{'K-span':>10} "
        f"{'D2H':>10} "
        f"{'Traceback':>10} "
        f"{'Total':>10} "
        f"{'Launches':>9}"
    )

    print("-" * 112)

    for length in SEQUENCE_LENGTHS:
        query, reference = make_sequences(length)

        cpu_result = smith_waterman(query, reference)

        measurements = []

        for _ in range(TRIALS):
            result = profile_one_run(
                query,
                reference,
                profiling_queue,
                context,
                device,
            )

            if result["score"] != cpu_result.score:
                raise AssertionError(
                    f"Score mismatch at length {length}: "
                    f"GPU={result['score']}, CPU={cpu_result.score}"
                )

            if (
                result["aligned_query"] != cpu_result.aligned_query
                or result["aligned_reference"] != cpu_result.aligned_reference
            ):
                raise AssertionError(
                    f"Alignment mismatch at length {length}"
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
            key: median([item[key] for item in measurements])
            for key in keys
        }

        launches = measurements[-1]["kernel_launches"]

        print(
            f"{length:7d} "
            f"{values['preparation_ms']:10.3f} "
            f"{values['h2d_ms']:10.3f} "
            f"{values['fill_ms']:10.3f} "
            f"{values['kernel_ms']:10.3f} "
            f"{values['kernel_span_ms']:10.3f} "
            f"{values['d2h_ms']:10.3f} "
            f"{values['reconstruction_ms']:10.3f} "
            f"{values['total_ms']:10.3f} "
            f"{launches:9d}"
        )

    print("-" * 112)
    print("\nAll GPU alignment results matched the CPU reference.")

    profiling_queue.finish()


if __name__ == "__main__":
    main()