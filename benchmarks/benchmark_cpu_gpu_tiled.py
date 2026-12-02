
"""Compare CPU, original GPU, and tiled GPU Smith-Waterman."""

import random
import statistics
import time

from src.alignment import smith_waterman
from src.gpu_alignment import smith_waterman_gpu
from src.gpu_alignment_tiled import smith_waterman_gpu_tiled


SEQUENCE_LENGTHS = [100, 250, 500, 1000, 2000]
REPETITIONS = 3


def generate_sequences(length, seed):
    rng = random.Random(seed)
    query = "".join(rng.choices("ACGT", k=length))

    reference = list(query)

    # Introduce approximately 10% mutations.
    mutation_count = max(1, length // 10)
    positions = rng.sample(range(length), mutation_count)

    for position in positions:
        alternatives = [base for base in "ACGT"
                        if base != reference[position]]
        reference[position] = rng.choice(alternatives)

    return query, "".join(reference)


def measure(function, query, reference):
    timings = []

    for _ in range(REPETITIONS):
        start = time.perf_counter()
        result = function(query, reference)
        timings.append(time.perf_counter() - start)

    return statistics.median(timings) * 1000, result


def main():
    print("Warming up CPU and GPU implementations...")

    warm_query, warm_reference = generate_sequences(32, 123)

    cpu_warm = smith_waterman(warm_query, warm_reference)
    original_warm = smith_waterman_gpu(
        warm_query, warm_reference
    )
    tiled_warm = smith_waterman_gpu_tiled(
        warm_query, warm_reference
    )

    assert cpu_warm == original_warm == tiled_warm

    print("Warmup complete.\n")
    print(
        f"{'Length':<10}"
        f"{'CPU (ms)':>12}"
        f"{'Original GPU':>16}"
        f"{'Tiled GPU':>14}"
        f"{'Tiled vs CPU':>15}"
        f"{'Result':>10}"
    )
    print("-" * 77)

    for length in SEQUENCE_LENGTHS:
        query, reference = generate_sequences(length, length)

        cpu_ms, cpu_result = measure(
            smith_waterman, query, reference
        )

        original_ms, original_result = measure(
            smith_waterman_gpu, query, reference
        )

        tiled_ms, tiled_result = measure(
            smith_waterman_gpu_tiled, query, reference
        )

        passed = (
            cpu_result == original_result == tiled_result
        )

        speedup = cpu_ms / tiled_ms

        print(
            f"{length:<10}"
            f"{cpu_ms:>12.3f}"
            f"{original_ms:>16.3f}"
            f"{tiled_ms:>14.3f}"
            f"{speedup:>14.2f}x"
            f"{'PASS' if passed else 'FAIL':>10}"
        )

        if not passed:
            raise AssertionError(
                f"CPU/GPU mismatch at sequence length {length}"
            )

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
