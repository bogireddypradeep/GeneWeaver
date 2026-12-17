
"""
GeneWeaver - Day 19: CPU/GPU Timing Stability Benchmark.

Measures execution-time stability using:
- Median
- Minimum and maximum
- Population standard deviation
- Coefficient of variation (CV)

Compares CPU, GPU 16x32, and AUTO implementations.
"""

import sys
import random
import statistics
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


REPETITIONS = 15
SEED = 1901

# Representative sequence shapes with approximately 25 million cells.
SEQUENCE_PAIRS = [
    (5000, 5000),       # Balanced
    (3000, 8333),       # Moderately asymmetric
    (1000, 25000),      # Highly asymmetric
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
    """Apply the current automatic dispatcher rule."""

    cells = (query_length + 1) * (reference_length + 1)
    shorter = min(query_length, reference_length)

    if (
        cells >= GPU_32_MIN_CELLS
        and shorter >= GPU_32_MIN_SHORTER_SEQUENCE
    ):
        return "GPU 16x32"

    return "CPU"


def calculate_statistics(values):
    """Calculate execution-time stability metrics."""

    average = statistics.mean(values)
    deviation = statistics.pstdev(values)

    cv = (
        (deviation / average) * 100
        if average > 0
        else 0.0
    )

    return {
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
        "std_dev": deviation,
        "cv": cv,
    }


def benchmark_pair(query_length, reference_length, case_index):

    query, reference = generate_sequences(
        query_length,
        reference_length,
        SEED + case_index,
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
    order_rng = random.Random(SEED + 500 + case_index)

    for repetition in range(REPETITIONS):

        execution_order = list(implementations.items())
        order_rng.shuffle(execution_order)

        print(
            f"  Run {repetition + 1}/{REPETITIONS}: "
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
                    f"Correctness failure: {name}, "
                    f"{query_length} x {reference_length}"
                )

    metrics = {
        name: calculate_statistics(values)
        for name, values in timings.items()
    }

    cells = (query_length + 1) * (reference_length + 1)
    shorter = min(query_length, reference_length)

    faster = (
        "GPU 16x32"
        if metrics["GPU 16x32"]["median"] < metrics["CPU"]["median"]
        else "CPU"
    )

    selected = expected_backend(query_length, reference_length)

    cpu_median = metrics["CPU"]["median"]
    gpu_median = metrics["GPU 16x32"]["median"]

    gpu_improvement = (
        (cpu_median - gpu_median) / cpu_median * 100
    )

    print("\n" + "=" * 90)
    print(f"Query length:       {query_length:,}")
    print(f"Reference length:   {reference_length:,}")
    print(f"Matrix cells:       {cells:,}")
    print(f"Shorter sequence:   {shorter:,}")
    print(f"Faster direct:      {faster}")
    print(f"AUTO rule:          {selected}")
    print(f"GPU improvement:    {gpu_improvement:+.2f}%")
    print("\nTiming stability:")

    print(
        f"{'Implementation':<15}"
        f"{'Median ms':>12}"
        f"{'Min ms':>11}"
        f"{'Max ms':>11}"
        f"{'Std Dev':>11}"
        f"{'CV %':>10}"
    )

    print("-" * 70)

    for name in implementations:
        item = metrics[name]

        print(
            f"{name:<15}"
            f"{item['median']:>12.3f}"
            f"{item['minimum']:>11.3f}"
            f"{item['maximum']:>11.3f}"
            f"{item['std_dev']:>11.3f}"
            f"{item['cv']:>10.2f}"
        )

    print("\nCorrectness: PASSED")

    return {
        "query": query_length,
        "reference": reference_length,
        "cells": cells,
        "faster": faster,
        "selected": selected,
        "gpu_improvement": gpu_improvement,
        "metrics": metrics,
    }


def main():

    print("=" * 100)
    print("GeneWeaver - Day 19 Timing Stability Benchmark")
    print("=" * 100)

    print(f"Sequence pairs: {len(SEQUENCE_PAIRS)}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"Random seed: {SEED}")
    print(f"GPU minimum cells: {GPU_32_MIN_CELLS:,}")
    print(
        "GPU minimum shorter sequence: "
        f"{GPU_32_MIN_SHORTER_SEQUENCE:,}"
    )
    print("Timing: End-to-end execution time")
    print("Execution order: Randomized")
    print("Variability: Population standard deviation and CV")

    print("\nWarming up implementations...")

    warmup = "ACGT" * 8
    smith_waterman(warmup, warmup)
    smith_waterman_gpu_tiled_32(warmup, warmup)
    smith_waterman_auto(warmup, warmup)

    results = []

    for index, (query_length, reference_length) in enumerate(
        SEQUENCE_PAIRS
    ):

        print(
            f"\nBenchmarking case {index + 1}/{len(SEQUENCE_PAIRS)}"
        )

        result = benchmark_pair(
            query_length,
            reference_length,
            index,
        )

        results.append(result)

    print("\n" + "=" * 100)
    print("DAY 19 FINAL SUMMARY")
    print("=" * 100)

    print(
        f"{'Shape':<22}"
        f"{'CPU CV %':>12}"
        f"{'GPU CV %':>12}"
        f"{'AUTO CV %':>12}"
        f"{'Faster':>13}"
        f"{'AUTO rule':>13}"
    )

    print("-" * 84)

    for item in results:
        metrics = item["metrics"]

        shape = (
            f"{item['query']}x{item['reference']}"
        )

        print(
            f"{shape:<22}"
            f"{metrics['CPU']['cv']:>12.2f}"
            f"{metrics['GPU 16x32']['cv']:>12.2f}"
            f"{metrics['AUTO']['cv']:>12.2f}"
            f"{item['faster']:>13}"
            f"{item['selected']:>13}"
        )

    correct_dispatch = sum(
        item["faster"] == item["selected"]
        for item in results
    )

    print("-" * 84)
    print(
        "AUTO selected the faster direct implementation in "
        f"{correct_dispatch}/{len(results)} cases."
    )

    print("\nAll correctness checks passed.")
    print("Day 19 benchmark completed.")


if __name__ == "__main__":
    main()
