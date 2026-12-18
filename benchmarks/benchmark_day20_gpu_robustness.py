
"""
GeneWeaver - Day 20: Real CPU/GPU Dispatcher Robustness.

Validates:
- Small and large sequence shapes.
- Matrix threshold boundaries.
- Shorter-sequence threshold boundaries.
- CPU/GPU/AUTO result consistency.
- Automatic CPU fallback after GPU RuntimeError.
"""

import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment import smith_waterman
from src.gpu_alignment_tiled_32 import smith_waterman_gpu_tiled_32
from src.auto_alignment import (
    smith_waterman_auto,
    GPU_32_MIN_CELLS,
    GPU_32_MIN_SHORTER_SEQUENCE,
)


SEED = 2001

# (query length, reference length, description)
TEST_CASES = [
    (100, 100, "Very small balanced"),
    (500, 500, "Small balanced"),
    (2499, 10000, "Shorter sequence below threshold"),
    (2500, 9995, "Matrix just below threshold"),
    (4999, 4999, "Matrix exactly at threshold"),
    (3000, 8333, "Moderately asymmetric"),
    (5000, 5000, "Large balanced"),
    (1000, 25000, "Highly asymmetric"),
]


def generate_sequences(query_length, reference_length, seed):
    """Generate deterministic DNA sequences with a shared region."""

    rng = random.Random(seed)
    bases = "ACGT"

    query = list(rng.choices(bases, k=query_length))
    reference = list(rng.choices(bases, k=reference_length))

    if query_length <= reference_length:
        start = (reference_length - query_length) // 2
        segment = query.copy()

        mutation_count = max(1, query_length // 10)

        for index in rng.sample(range(query_length), mutation_count):
            alternatives = [
                base for base in bases if base != segment[index]
            ]
            segment[index] = rng.choice(alternatives)

        reference[start:start + query_length] = segment

    else:
        start = (query_length - reference_length) // 2
        segment = reference.copy()

        mutation_count = max(1, reference_length // 10)

        for index in rng.sample(range(reference_length), mutation_count):
            alternatives = [
                base for base in bases if base != segment[index]
            ]
            segment[index] = rng.choice(alternatives)

        query[start:start + reference_length] = segment

    return "".join(query), "".join(reference)


def expected_backend(query_length, reference_length):
    """Return the backend selected by the current dispatch rule."""

    cells = (query_length + 1) * (reference_length + 1)
    shorter = min(query_length, reference_length)

    if (
        cells >= GPU_32_MIN_CELLS
        and shorter >= GPU_32_MIN_SHORTER_SEQUENCE
    ):
        return "GPU 16x32"

    return "CPU"


def timed_execution(function, query, reference):
    """Execute an alignment and return its result and elapsed time."""

    start = time.perf_counter()
    result = function(query, reference)
    elapsed_ms = (time.perf_counter() - start) * 1000

    return result, elapsed_ms


def benchmark_case(index, query_length, reference_length, description):

    query, reference = generate_sequences(
        query_length,
        reference_length,
        SEED + index,
    )

    cells = (query_length + 1) * (reference_length + 1)
    shorter = min(query_length, reference_length)

    selected_backend = expected_backend(
        query_length,
        reference_length,
    )

    print("\n" + "=" * 85)
    print(f"CASE {index}: {description}")
    print("=" * 85)

    print(f"Query length:       {query_length:,}")
    print(f"Reference length:   {reference_length:,}")
    print(f"Matrix cells:       {cells:,}")
    print(f"Shorter sequence:   {shorter:,}")
    print(f"AUTO expected:      {selected_backend}")

    # CPU execution
    cpu_result, cpu_ms = timed_execution(
        smith_waterman,
        query,
        reference,
    )

    print(f"CPU time:           {cpu_ms:.3f} ms")

    # Direct GPU execution
    gpu_result = None
    gpu_ms = None
    gpu_error = None

    try:
        gpu_result, gpu_ms = timed_execution(
            smith_waterman_gpu_tiled_32,
            query,
            reference,
        )

        print(f"GPU time:           {gpu_ms:.3f} ms")

        assert gpu_result == cpu_result, (
            "CPU/GPU alignment mismatch"
        )

        print("Direct GPU correctness: PASSED")

    except RuntimeError as error:
        gpu_error = str(error)

        print("Direct GPU execution: FAILED")
        print(f"RuntimeError: {gpu_error}")

    # Automatic dispatcher execution
    auto_result, auto_ms = timed_execution(
        smith_waterman_auto,
        query,
        reference,
    )

    print(f"AUTO time:          {auto_ms:.3f} ms")

    assert auto_result == cpu_result, (
        "AUTO result does not match CPU result"
    )

    print("AUTO correctness: PASSED")

    if gpu_result is not None:
        assert auto_result == gpu_result
        print("CPU/GPU/AUTO consistency: PASSED")

    elif selected_backend == "GPU 16x32":
        print("AUTO correctness: PASSED with GPU fallback")
    else:
        print("AUTO correctly used CPU dispatch")

    return {
        "shape": f"{query_length}x{reference_length}",
        "cells": cells,
        "shorter": shorter,
        "selected": selected_backend,
        "cpu_ms": cpu_ms,
        "gpu_ms": gpu_ms,
        "auto_ms": auto_ms,
        "gpu_error": gpu_error,
    }


def main():

    print("=" * 85)
    print("GeneWeaver - Day 20 Real CPU/GPU Robustness Benchmark")
    print("=" * 85)

    print(f"Test cases: {len(TEST_CASES)}")
    print(f"Random seed: {SEED}")
    print(f"GPU minimum cells: {GPU_32_MIN_CELLS:,}")
    print(
        "GPU minimum shorter sequence: "
        f"{GPU_32_MIN_SHORTER_SEQUENCE:,}"
    )

    print("\nWarming up CPU and GPU...")

    warmup = "ACGT" * 8

    smith_waterman(warmup, warmup)
    smith_waterman_gpu_tiled_32(warmup, warmup)
    smith_waterman_auto(warmup, warmup)

    print("Warm-up completed.")

    results = []

    for index, (query_length, reference_length, description) in enumerate(
        TEST_CASES,
        start=1,
    ):
        result = benchmark_case(
            index,
            query_length,
            reference_length,
            description,
        )

        results.append(result)

    print("\n" + "=" * 105)
    print("DAY 20 FINAL SUMMARY")
    print("=" * 105)

    print(
        f"{'Shape':<15}"
        f"{'Cells':>14}"
        f"{'AUTO':>12}"
        f"{'CPU ms':>12}"
        f"{'GPU ms':>12}"
        f"{'AUTO ms':>12}"
        f"{'GPU status':>16}"
    )

    print("-" * 105)

    for item in results:

        gpu_time = (
            f"{item['gpu_ms']:.3f}"
            if item["gpu_ms"] is not None
            else "N/A"
        )

        gpu_status = (
            "PASSED"
            if item["gpu_error"] is None
            else "RUNTIME ERROR"
        )

        print(
            f"{item['shape']:<15}"
            f"{item['cells']:>14,}"
            f"{item['selected']:>12}"
            f"{item['cpu_ms']:>12.3f}"
            f"{gpu_time:>12}"
            f"{item['auto_ms']:>12.3f}"
            f"{gpu_status:>16}"
        )

    print("-" * 105)

    print(
        f"Cases completed: {len(results)}/{len(TEST_CASES)}"
    )

    print("All AUTO-versus-CPU correctness checks passed.")
    print("Day 20 benchmark completed.")


if __name__ == "__main__":
    main()
