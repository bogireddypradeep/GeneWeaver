
"""
GeneWeaver - Day 12: GPU Tile Size Benchmark

Compares:
1. CPU Smith-Waterman
2. Original anti-diagonal GPU
3. Tiled GPU (16x16)
4. Experimental tiled GPU (16x32)

All implementations use identical sequences and scoring.
Reports median end-to-end execution time.
"""

import random
import statistics
import time

from src.alignment import smith_waterman
from src.gpu_alignment import smith_waterman_gpu
from src.gpu_alignment_tiled import smith_waterman_gpu_tiled
from src.gpu_alignment_tiled_32 import smith_waterman_gpu_tiled_32


LENGTHS = [100, 250, 500, 1000, 2000]
REPETITIONS = 5


def generate_sequences(length):
    """Generate reproducible DNA sequences with approximately 10% mutations."""
    rng = random.Random(length)

    query = "".join(rng.choices("ACGT", k=length))
    reference = list(query)

    mutation_count = max(1, length // 10)

    for _ in range(mutation_count):
        index = rng.randrange(length)
        alternatives = [base for base in "ACGT" if base != reference[index]]
        reference[index] = rng.choice(alternatives)

    return query, "".join(reference)


def measure(function, query, reference):
    """Measure median end-to-end execution time in milliseconds."""
    timings = []

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        result = function(query, reference)
        elapsed = time.perf_counter() - start

        timings.append(elapsed * 1000)

    return result, statistics.median(timings)


def benchmark_length(length):
    query, reference = generate_sequences(length)

    implementations = [
        ("CPU", smith_waterman),
        ("Original GPU", smith_waterman_gpu),
        ("GPU 16x16", smith_waterman_gpu_tiled),
        ("GPU 16x32", smith_waterman_gpu_tiled_32),
    ]

    results = {}

    # Warm up every implementation before collecting timings.
    for name, function in implementations:
        function(query[:16], reference[:16])

    # Measure every implementation on the same input.
    for name, function in implementations:
        result, elapsed = measure(function, query, reference)
        results[name] = (result, elapsed)

    cpu_result = results["CPU"][0]

    # Verify exact alignment-result equivalence.
    for name, (result, _) in results.items():
        if result != cpu_result:
            raise AssertionError(
                f"{name} produced a different result at length {length}."
            )

    return {
        name: elapsed
        for name, (_, elapsed) in results.items()
    }


def main():
    print("=" * 100)
    print("GeneWeaver - Day 12 GPU Tile Size Benchmark")
    print("=" * 100)

    print(f"Repetitions per implementation: {REPETITIONS}")
    print("Timing: median end-to-end execution time")
    print("Correctness: complete AlignmentResult comparison")
    print()

    print(
        f"{'Length':>8} "
        f"{'CPU (ms)':>12} "
        f"{'Original GPU':>14} "
        f"{'GPU 16x16':>12} "
        f"{'GPU 16x32':>12} "
        f"{'16x32 vs 16x16':>17}"
    )

    print("-" * 100)

    for length in LENGTHS:
        timings = benchmark_length(length)

        cpu = timings["CPU"]
        original = timings["Original GPU"]
        tiled_16 = timings["GPU 16x16"]
        tiled_32 = timings["GPU 16x32"]

        ratio = tiled_16 / tiled_32 if tiled_32 > 0 else 0

        print(
            f"{length:>8} "
            f"{cpu:>12.3f} "
            f"{original:>14.3f} "
            f"{tiled_16:>12.3f} "
            f"{tiled_32:>12.3f} "
            f"{ratio:>14.2f}x"
        )

    print("-" * 100)
    print()
    print("Interpretation:")
    print("- Ratio above 1.00x: 16x32 is faster than 16x16.")
    print("- Ratio below 1.00x: 16x32 is slower than 16x16.")
    print("- All timings are end-to-end, not kernel-only timings.")
    print("- No implementation is promoted based on one benchmark run.")


if __name__ == "__main__":
    main()
