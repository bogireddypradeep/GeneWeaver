
"""
GeneWeaver - Day 14: CPU/GPU Performance Crossover Benchmark

Compares:
1. CPU Smith-Waterman
2. GPU tiled 16x16
3. Experimental GPU tiled 16x32

Focus:
- Finding the CPU/GPU performance crossover
- Median execution time
- Correctness verification
- Five repetitions per implementation
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import random
import statistics
import time

from src.alignment import smith_waterman
from src.gpu_alignment_tiled import smith_waterman_gpu_tiled
from src.gpu_alignment_tiled_32 import smith_waterman_gpu_tiled_32


LENGTHS = [3000, 3250, 3500, 3750, 4000]
REPETITIONS = 5


def generate_sequences(length):
    """Generate reproducible DNA sequences with approximately 10% mutations."""

    rng = random.Random(length)

    query = "".join(rng.choices("ACGT", k=length))
    reference = list(query)

    mutation_count = max(1, length // 10)

    for _ in range(mutation_count):
        index = rng.randrange(length)

        alternatives = [
            base for base in "ACGT"
            if base != reference[index]
        ]

        reference[index] = rng.choice(alternatives)

    return query, "".join(reference)


def measure(function, query, reference):
    """Return the result and median execution time in milliseconds."""

    timings = []
    result = None

    for _ in range(REPETITIONS):
        start = time.perf_counter()

        result = function(query, reference)

        elapsed = time.perf_counter() - start
        timings.append(elapsed * 1000)

    return result, statistics.median(timings)


def benchmark_length(length):

    print(f"\nBenchmarking sequence length: {length}")

    query, reference = generate_sequences(length)

    implementations = [
        ("CPU", smith_waterman),
        ("GPU 16x16", smith_waterman_gpu_tiled),
        ("GPU 16x32", smith_waterman_gpu_tiled_32),
    ]

    results = {}

    # Warm up all implementations.
    for name, function in implementations:
        function(query[:16], reference[:16])

    # Measure execution time.
    for name, function in implementations:

        result, elapsed = measure(
            function,
            query,
            reference
        )

        results[name] = (result, elapsed)
        print(f"{name}: {elapsed:.3f} ms")

    # Verify complete alignment results.
    cpu_result = results["CPU"][0]

    for name, (result, _) in results.items():

        if result != cpu_result:
            raise AssertionError(
                f"{name} returned an incorrect result "
                f"for sequence length {length}"
            )

    print("Correctness: PASSED")

    return {
        name: elapsed
        for name, (_, elapsed) in results.items()
    }


def main():

    print("=" * 85)
    print("GeneWeaver - Day 14 CPU/GPU Crossover Benchmark")
    print("=" * 85)

    print(f"Sequence lengths: {LENGTHS}")
    print(f"Repetitions: {REPETITIONS}")
    print("Timing: Median end-to-end execution time")

    print("\nStarting benchmarks...")

    print("-" * 85)

    print(
        f"{'Length':>10}"
        f"{'CPU (ms)':>15}"
        f"{'GPU 16x16':>15}"
        f"{'GPU 16x32':>15}"
        f"{'CPU/GPU32':>15}"
        f"{'Faster':>12}"
    )

    print("-" * 85)

    crossover_candidates = []

    for length in LENGTHS:

        timings = benchmark_length(length)

        cpu = timings["CPU"]
        gpu16 = timings["GPU 16x16"]
        gpu32 = timings["GPU 16x32"]

        cpu_gpu_ratio = cpu / gpu32 if gpu32 > 0 else 0

        faster = "GPU 16x32" if gpu32 < cpu else "CPU"

        if gpu32 < cpu:
            crossover_candidates.append(length)

        print(
            f"{length:>10}"
            f"{cpu:>15.3f}"
            f"{gpu16:>15.3f}"
            f"{gpu32:>15.3f}"
            f"{cpu_gpu_ratio:>14.2f}x"
            f"{faster:>12}"
        )

    print("-" * 85)

    print("\nBenchmark completed.")

    if crossover_candidates:
        print(
            "GPU 16x32 outperformed CPU at tested lengths:",
            crossover_candidates
        )
        print(
            "The first tested GPU-faster length:",
            min(crossover_candidates)
        )
    else:
        print("No GPU 16x32 crossover observed at tested lengths.")

    print("\nCorrectness checks passed for all completed lengths.")
    print("A crossover is only established within the tested range.")


if __name__ == "__main__":
    main()
