
"""
GeneWeaver - Automatic CPU/GPU Dispatcher Benchmark.

Compares:
1. Optimized CPU Smith-Waterman
2. Experimental GPU 16x32 Smith-Waterman
3. Automatic CPU/GPU dispatcher

Uses identical deterministic sequences and verifies correctness.
Reports median end-to-end execution time.
"""

import random
import statistics
import time

from src.alignment import smith_waterman
from src.gpu_alignment_tiled_32 import smith_waterman_gpu_tiled_32
from src.auto_alignment import smith_waterman_auto, GPU_32_MIN_CELLS


SEQUENCE_LENGTHS = [3000, 3250, 3500, 3750, 4000]
REPETITIONS = 5
SEED = 2026


def generate_sequences(length, seed):
    """Generate deterministic DNA sequences."""

    rng = random.Random(seed)
    bases = "ACGT"

    query = "".join(
        rng.choices(bases, k=length)
    )

    reference = "".join(
        rng.choices(bases, k=length)
    )

    return query, reference


def measure(function, query, reference):
    """Measure median execution time in milliseconds."""

    timings = []
    result = None

    for _ in range(REPETITIONS):
        start = time.perf_counter()

        result = function(query, reference)

        elapsed = time.perf_counter() - start
        timings.append(elapsed * 1000)

    return statistics.median(timings), result


def main():
    print("=" * 100)
    print("GeneWeaver - Day 15 Automatic Dispatcher Benchmark")
    print("=" * 100)

    print(f"Sequence lengths: {SEQUENCE_LENGTHS}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"GPU threshold: {GPU_32_MIN_CELLS:,} matrix cells")
    print("Timing: Median end-to-end execution time")
    print()

    print(
        f"{'Length':>8}"
        f"{'CPU (ms)':>14}"
        f"{'GPU 16x32 (ms)':>18}"
        f"{'AUTO (ms)':>14}"
        f"{'AUTO Backend':>16}"
        f"{'Correct':>12}"
    )

    print("-" * 100)

    for length in SEQUENCE_LENGTHS:
        query, reference = generate_sequences(
            length,
            SEED + length,
        )

        cpu_time, cpu_result = measure(
            smith_waterman,
            query,
            reference,
        )

        gpu_time, gpu_result = measure(
            smith_waterman_gpu_tiled_32,
            query,
            reference,
        )

        auto_time, auto_result = measure(
            smith_waterman_auto,
            query,
            reference,
        )

        correct = (
            cpu_result == gpu_result == auto_result
        )

        matrix_cells = (
            (len(query) + 1) * (len(reference) + 1)
        )

        backend = (
            "GPU 16x32"
            if matrix_cells >= GPU_32_MIN_CELLS
            else "CPU"
        )

        print(
            f"{length:>8}"
            f"{cpu_time:>14.3f}"
            f"{gpu_time:>18.3f}"
            f"{auto_time:>14.3f}"
            f"{backend:>16}"
            f"{str(correct):>12}"
        )

        if not correct:
            raise AssertionError(
                f"Alignment mismatch at sequence length {length}"
            )

    print("-" * 100)
    print("Benchmark completed successfully.")


if __name__ == "__main__":
    main()
