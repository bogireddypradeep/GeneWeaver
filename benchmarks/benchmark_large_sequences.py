
"""
GeneWeaver - Day 13: Large Sequence Benchmark

Compares:
1. CPU Smith-Waterman
2. GPU tiled 16x16
3. Experimental GPU tiled 16x32

Focus:
- Large DNA sequence performance
- Correctness verification
- Median execution time
- GPU tile-size comparison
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


LENGTHS = [2500, 3000, 4000]
REPETITIONS = 3


def generate_sequences(length):
    """Generate reproducible DNA sequences with 10% mutations."""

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
    """Measure median execution time in milliseconds."""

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

    # Warm-up
    for name, function in implementations:
        function(query[:16], reference[:16])

    # Benchmark
    for name, function in implementations:

        result, elapsed = measure(
            function,
            query,
            reference
        )

        results[name] = (result, elapsed)

        print(f"{name}: {elapsed:.3f} ms")

    # Verify correctness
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

    print("=" * 75)
    print("GeneWeaver - Day 13 Large Sequence Benchmark")
    print("=" * 75)

    print(f"Sequence lengths: {LENGTHS}")
    print(f"Repetitions: {REPETITIONS}")
    print("Timing: Median end-to-end execution time")

    print("\nStarting benchmarks...")

    print("\n" + "-" * 75)

    print(
        f"{'Length':>10}"
        f"{'CPU (ms)':>15}"
        f"{'GPU 16x16':>15}"
        f"{'GPU 16x32':>15}"
        f"{'16x32 Speedup':>17}"
    )

    print("-" * 75)

    for length in LENGTHS:

        timings = benchmark_length(length)

        cpu = timings["CPU"]
        gpu16 = timings["GPU 16x16"]
        gpu32 = timings["GPU 16x32"]

        speedup = gpu16 / gpu32 if gpu32 > 0 else 0

        print(
            f"{length:>10}"
            f"{cpu:>15.3f}"
            f"{gpu16:>15.3f}"
            f"{gpu32:>15.3f}"
            f"{speedup:>16.2f}x"
        )

    print("-" * 75)

    print("\nBenchmark completed.")
    print("All implementations must produce identical results.")
    print("Speedup above 1.0x means GPU 16x32 is faster than GPU 16x16.")


if __name__ == "__main__":
    main()
