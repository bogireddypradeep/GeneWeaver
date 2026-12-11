
"""
GeneWeaver - Day 16 Randomized CPU/GPU Benchmark.

Tests balanced and asymmetric sequence lengths at
approximately 20M, 25M, and 30M matrix cells.

Improvements:
- Randomized implementation execution order.
- Median timing across repetitions.
- Correctness verification.
- Deterministic DNA sequence generation.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import random
import statistics
import time

from src.alignment import smith_waterman
from src.gpu_alignment_tiled_32 import smith_waterman_gpu_tiled_32
from src.auto_alignment import smith_waterman_auto, GPU_32_MIN_CELLS


SEQUENCE_PAIRS = [
    # Approximately 20 million cells
    (4472, 4472),
    (2236, 8944),
    (1000, 20000),

    # Approximately 25 million cells
    (5000, 5000),
    (2500, 10000),
    (1000, 25000),

    # Approximately 30 million cells
    (5477, 5477),
    (2738, 10955),
    (1000, 30000),
]

REPETITIONS = 7
SEED = 2026


def generate_sequences(query_length, reference_length, seed):
    """Generate deterministic DNA sequences with a homologous region."""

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


def benchmark_pair(query_length, reference_length, index):

    query, reference = generate_sequences(
        query_length,
        reference_length,
        SEED + index,
    )

    matrix_cells = (
        (query_length + 1) * (reference_length + 1)
    )

    implementations = {
        "CPU": smith_waterman,
        "GPU 16x32": smith_waterman_gpu_tiled_32,
        "AUTO": smith_waterman_auto,
    }

    timings = {
        name: [] for name in implementations
    }

    reference_result = None

    # Randomize implementation order independently per repetition.
    order_rng = random.Random(SEED + 1000 + index)

    for repetition in range(REPETITIONS):

        execution_order = list(implementations.items())
        order_rng.shuffle(execution_order)

        print(
            f"  Repetition {repetition + 1}/{REPETITIONS}: "
            + " -> ".join(name for name, _ in execution_order)
        )

        for name, function in execution_order:

            start = time.perf_counter()
            result = function(query, reference)
            elapsed = (time.perf_counter() - start) * 1000

            timings[name].append(elapsed)

            if reference_result is None:
                reference_result = result
            elif result != reference_result:
                raise AssertionError(
                    f"{name} returned an incorrect result for "
                    f"{query_length} x {reference_length}"
                )

    medians = {
        name: statistics.median(values)
        for name, values in timings.items()
    }

    cpu_time = medians["CPU"]
    gpu_time = medians["GPU 16x32"]
    auto_time = medians["AUTO"]

    if gpu_time < cpu_time:
        faster = "GPU"
        improvement = (cpu_time - gpu_time) / cpu_time * 100
    else:
        faster = "CPU"
        improvement = (gpu_time - cpu_time) / gpu_time * 100

    expected_backend = (
        "GPU 16x32"
        if matrix_cells >= GPU_32_MIN_CELLS
        else "CPU"
    )

    print("\n" + "-" * 95)
    print(
        f"Query: {query_length:,} | "
        f"Reference: {reference_length:,} | "
        f"Cells: {matrix_cells:,}"
    )
    print(f"CPU median: {cpu_time:.3f} ms")
    print(f"GPU median: {gpu_time:.3f} ms")
    print(f"AUTO median: {auto_time:.3f} ms")
    print("Correctness: PASSED")
    print(f"Faster direct implementation: {faster}")
    print(f"Relative timing difference: {improvement:.2f}%")
    print(f"Current AUTO rule selects: {expected_backend}")

    return {
        "query": query_length,
        "reference": reference_length,
        "cells": matrix_cells,
        "cpu": cpu_time,
        "gpu": gpu_time,
        "auto": auto_time,
        "faster": faster,
        "backend": expected_backend,
    }


def main():

    print("=" * 105)
    print("GeneWeaver - Day 16 Randomized CPU/GPU Benchmark")
    print("=" * 105)

    print(f"Sequence pairs: {len(SEQUENCE_PAIRS)}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Current GPU threshold: {GPU_32_MIN_CELLS:,} cells")
    print("Timing: Median end-to-end execution time")
    print("Execution order: Randomized per repetition")

    print("\nWarming up implementations...")

    warmup = "ACGT" * 8

    smith_waterman(warmup, warmup)
    smith_waterman_gpu_tiled_32(warmup, warmup)
    smith_waterman_auto(warmup, warmup)

    all_results = []

    for index, (query_length, reference_length) in enumerate(
        SEQUENCE_PAIRS
    ):

        print(
            f"\nBenchmarking pair {index + 1}/{len(SEQUENCE_PAIRS)}"
        )

        result = benchmark_pair(
            query_length,
            reference_length,
            index,
        )

        all_results.append(result)

    print("\n" + "=" * 115)
    print("FINAL RESULTS")
    print("=" * 115)

    print(
        f"{'Query':>8}"
        f"{'Reference':>12}"
        f"{'Cells':>15}"
        f"{'CPU ms':>12}"
        f"{'GPU ms':>12}"
        f"{'AUTO ms':>12}"
        f"{'Faster':>10}"
        f"{'AUTO rule':>14}"
    )

    print("-" * 115)

    for result in all_results:
        print(
            f"{result['query']:>8,}"
            f"{result['reference']:>12,}"
            f"{result['cells']:>15,}"
            f"{result['cpu']:>12.3f}"
            f"{result['gpu']:>12.3f}"
            f"{result['auto']:>12.3f}"
            f"{result['faster']:>10}"
            f"{result['backend']:>14}"
        )

    print("-" * 115)

    gpu_wins = sum(
        1 for result in all_results
        if result["faster"] == "GPU"
    )

    cpu_wins = len(all_results) - gpu_wins

    print(f"\nGPU wins: {gpu_wins}")
    print(f"CPU wins: {cpu_wins}")
    print("\nAll correctness checks passed.")
    print("Randomized benchmark completed.")


if __name__ == "__main__":
    main()
