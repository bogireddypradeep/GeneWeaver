
"""
GeneWeaver - Day 17: CPU/GPU Dispatcher Boundary Validation.

Validates the Day 16 shape-aware dispatcher around:
- 25 million matrix cells
- 2,500 bases in the shorter sequence

Uses randomized execution order, median timings,
deterministic DNA sequences, and correctness checks.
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


REPETITIONS = 5
SEED = 1701

# Boundary-focused and shape-focused cases.
SEQUENCE_PAIRS = [
    # Shorter sequence around 2,500 boundary.
    (2499, 10000),
    (2500, 10000),
    (2501, 10000),

    # Balanced and moderately asymmetric.
    (5000, 5000),
    (3500, 7500),
    (3000, 9000),

    # Highly asymmetric cases.
    (1000, 25000),
    (1500, 20000),
    (2000, 15000),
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
    """Apply the exact Day 16 dispatcher decision rule."""

    cells = (query_length + 1) * (reference_length + 1)
    shorter = min(query_length, reference_length)

    if (
        cells >= GPU_32_MIN_CELLS
        and shorter >= GPU_32_MIN_SHORTER_SEQUENCE
    ):
        return "GPU 16x32"

    return "CPU"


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

    timings = {name: [] for name in implementations}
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

    medians = {
        name: statistics.median(values)
        for name, values in timings.items()
    }

    cells = (query_length + 1) * (reference_length + 1)
    shorter = min(query_length, reference_length)

    faster = (
        "GPU 16x32"
        if medians["GPU 16x32"] < medians["CPU"]
        else "CPU"
    )

    selected = expected_backend(query_length, reference_length)

    print("\n" + "-" * 90)
    print(f"Query length:     {query_length:,}")
    print(f"Reference length: {reference_length:,}")
    print(f"Matrix cells:     {cells:,}")
    print(f"Shorter sequence: {shorter:,}")
    print(f"CPU median:       {medians['CPU']:.3f} ms")
    print(f"GPU median:       {medians['GPU 16x32']:.3f} ms")
    print(f"AUTO median:      {medians['AUTO']:.3f} ms")
    print(f"Faster direct:    {faster}")
    print(f"AUTO rule:        {selected}")
    print("Correctness:      PASSED")

    return {
        "query": query_length,
        "reference": reference_length,
        "cells": cells,
        "shorter": shorter,
        "cpu": medians["CPU"],
        "gpu": medians["GPU 16x32"],
        "auto": medians["AUTO"],
        "faster": faster,
        "selected": selected,
    }


def main():

    print("=" * 105)
    print("GeneWeaver - Day 17 Dispatcher Boundary Validation")
    print("=" * 105)

    print(f"Sequence pairs: {len(SEQUENCE_PAIRS)}")
    print(f"Repetitions: {REPETITIONS}")
    print(f"GPU minimum cells: {GPU_32_MIN_CELLS:,}")
    print(
        "GPU minimum shorter sequence: "
        f"{GPU_32_MIN_SHORTER_SEQUENCE:,}"
    )
    print("Timing: Median end-to-end execution time")
    print("Execution order: Randomized")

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

    print("\n" + "=" * 115)
    print("DAY 17 FINAL RESULTS")
    print("=" * 115)

    print(
        f"{'Query':>8}"
        f"{'Reference':>12}"
        f"{'Cells':>15}"
        f"{'Shorter':>10}"
        f"{'CPU ms':>11}"
        f"{'GPU ms':>11}"
        f"{'AUTO ms':>11}"
        f"{'Faster':>12}"
        f"{'AUTO rule':>13}"
    )

    print("-" * 115)

    for item in results:
        print(
            f"{item['query']:>8,}"
            f"{item['reference']:>12,}"
            f"{item['cells']:>15,}"
            f"{item['shorter']:>10,}"
            f"{item['cpu']:>11.3f}"
            f"{item['gpu']:>11.3f}"
            f"{item['auto']:>11.3f}"
            f"{item['faster']:>12}"
            f"{item['selected']:>13}"
        )

    gpu_wins = sum(
        item["faster"] == "GPU 16x32"
        for item in results
    )

    cpu_wins = len(results) - gpu_wins

    correct_dispatch = sum(
        item["faster"] == item["selected"]
        for item in results
    )

    print("-" * 115)
    print(f"GPU faster cases: {gpu_wins}")
    print(f"CPU faster cases: {cpu_wins}")
    print(
        "AUTO selected the faster direct implementation in "
        f"{correct_dispatch}/{len(results)} cases."
    )
    print("\nAll correctness checks passed.")
    print("Day 17 benchmark completed.")


if __name__ == "__main__":
    main()
