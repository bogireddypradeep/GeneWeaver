
"""
GeneWeaver - Day 8: CPU vs GPU Performance Benchmark

Compares Numba CPU Smith-Waterman against OpenCL GPU Smith-Waterman.
Measures complete function execution time, including GPU transfers
and kernel launches.
"""

import random
import statistics
import time

from src.alignment import smith_waterman
from src.gpu_alignment import smith_waterman_gpu


SEQUENCE_LENGTHS = [100, 250, 500, 1000, 2000]
REPETITIONS = 3
DNA_BASES = "ACGT"


def generate_sequences(length, seed):
    """Generate reproducible DNA sequences with a shared sequence pattern."""
    rng = random.Random(seed)

    reference = "".join(rng.choices(DNA_BASES, k=length))
    query = list(reference)

    # Introduce mutations into approximately 10% of query positions.
    mutation_count = max(1, length // 10)

    for position in rng.sample(range(length), mutation_count):
        alternatives = [base for base in DNA_BASES if base != query[position]]
        query[position] = rng.choice(alternatives)

    return "".join(query), reference


def results_match(cpu_result, gpu_result):
    """Check whether CPU and GPU alignment results are identical."""
    fields = (
        "score",
        "aligned_query",
        "aligned_reference",
        "query_start",
        "query_end",
        "reference_start",
        "reference_end",
    )

    return all(
        getattr(cpu_result, field) == getattr(gpu_result, field)
        for field in fields
    )


def benchmark_function(function, query, reference):
    """Measure repeated complete function execution times."""
    timings = []

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        result = function(query, reference)
        elapsed = time.perf_counter() - start

        timings.append(elapsed)

    return result, timings


def main():
    print("=" * 72)
    print("GENEWEAVER: CPU vs GPU SMITH-WATERMAN BENCHMARK")
    print("=" * 72)

    print("\nInitializing CPU JIT and GPU resources...")

    # Warm up Numba compilation and OpenCL initialization.
    warmup_query = "ACGTACGTACGTACGT"
    warmup_reference = "ACGTACGTACGTACGT"

    smith_waterman(warmup_query, warmup_reference)
    smith_waterman_gpu(warmup_query, warmup_reference)

    print("CPU and GPU initialization completed.")

    print(f"\nSequence lengths: {SEQUENCE_LENGTHS}")
    print(f"Repetitions per implementation: {REPETITIONS}")

    print("\n" + "-" * 72)
    print(
        f"{'Length':>8} {'CPU (ms)':>12} {'GPU (ms)':>12} "
        f"{'Speedup':>12} {'Result':>12}"
    )
    print("-" * 72)

    benchmark_results = []

    for length in SEQUENCE_LENGTHS:
        query, reference = generate_sequences(length, seed=length)

        cpu_result, cpu_times = benchmark_function(
            smith_waterman, query, reference
        )

        gpu_result, gpu_times = benchmark_function(
            smith_waterman_gpu, query, reference
        )

        if not results_match(cpu_result, gpu_result):
            raise RuntimeError(
                f"CPU/GPU alignment mismatch at sequence length {length}."
            )

        cpu_median = statistics.median(cpu_times)
        gpu_median = statistics.median(gpu_times)

        speedup = cpu_median / gpu_median if gpu_median > 0 else float("inf")

        benchmark_results.append(
            (length, cpu_median, gpu_median, speedup)
        )

        print(
            f"{length:>8} "
            f"{cpu_median * 1000:>12.3f} "
            f"{gpu_median * 1000:>12.3f} "
            f"{speedup:>11.2f}x "
            f"{'PASS':>12}"
        )

    print("-" * 72)

    print("\nDETAILED RESULTS")
    print("=" * 72)

    for length, cpu_time, gpu_time, speedup in benchmark_results:
        print(f"\nSequence length: {length} bases")
        print(f"CPU median:      {cpu_time * 1000:.3f} ms")
        print(f"GPU median:      {gpu_time * 1000:.3f} ms")
        print(f"Speedup:         {speedup:.2f}x")

        if speedup > 1:
            print("Observation:     GPU was faster.")
        elif speedup < 1:
            print("Observation:     CPU was faster.")
        else:
            print("Observation:     Equal execution time.")

    print("\nAll CPU/GPU alignment comparisons passed.")
    print("Benchmark completed successfully.")


if __name__ == "__main__":
    main()
