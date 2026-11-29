
"""
GeneWeaver - FASTA Parser Performance Benchmark

Measures parsing time, records per second, and bases per second.
Uses synthetic DNA sequences for reproducible testing.
"""

import statistics
import tempfile
import time
from pathlib import Path

from src.fasta_parser import parse_fasta


def generate_fasta_file(
    file_path: Path,
    record_count: int = 1000,
    sequence_length: int = 1000,
) -> int:
    """Generate a synthetic FASTA file and return total bases."""

    pattern = "ACGT"

    with file_path.open("w", encoding="utf-8") as fasta_file:
        for index in range(record_count):
            sequence = (pattern * (sequence_length // 4 + 1))[
                :sequence_length
            ]

            fasta_file.write(f">gene_{index + 1}\n")

            for position in range(0, sequence_length, 80):
                fasta_file.write(
                    sequence[position:position + 80] + "\n"
                )

    return record_count * sequence_length


def run_benchmark(
    file_path: Path,
    record_count: int,
    total_bases: int,
    repetitions: int = 5,
) -> None:
    """Measure FASTA parsing performance."""

    # Warm-up run.
    parsed_sequences = parse_fasta(str(file_path))

    if len(parsed_sequences) != record_count:
        raise RuntimeError("Warm-up parsing returned an incorrect record count.")

    execution_times = []

    for run_number in range(1, repetitions + 1):
        start_time = time.perf_counter()

        parsed_sequences = parse_fasta(str(file_path))

        elapsed = time.perf_counter() - start_time

        if len(parsed_sequences) != record_count:
            raise RuntimeError("Parsing returned an incorrect record count.")

        execution_times.append(elapsed)

        print(
            f"Run {run_number}: {elapsed:.6f} seconds"
        )

    average_time = statistics.mean(execution_times)
    best_time = min(execution_times)
    worst_time = max(execution_times)

    records_per_second = record_count / average_time
    bases_per_second = total_bases / average_time

    print("\n========== FASTA BENCHMARK RESULTS ==========")
    print(f"Records processed       : {record_count:,}")
    print(f"Bases processed         : {total_bases:,}")
    print(f"Measured repetitions    : {repetitions}")
    print(f"Average execution time  : {average_time:.6f} seconds")
    print(f"Best execution time     : {best_time:.6f} seconds")
    print(f"Worst execution time    : {worst_time:.6f} seconds")
    print(f"Records per second      : {records_per_second:,.2f}")
    print(f"Bases per second        : {bases_per_second:,.2f}")
    print("=============================================")


def main() -> None:
    record_count = 1000
    sequence_length = 1000

    with tempfile.TemporaryDirectory() as temp_directory:
        fasta_path = Path(temp_directory) / "benchmark.fasta"

        total_bases = generate_fasta_file(
            fasta_path,
            record_count,
            sequence_length,
        )

        print("GeneWeaver FASTA Parser Benchmark")
        print(f"Generated FASTA file: {fasta_path.stat().st_size:,} bytes")
        print(f"Records: {record_count:,}")
        print(f"Sequence length: {sequence_length:,} bases\n")

        run_benchmark(
            fasta_path,
            record_count,
            total_bases,
        )


if __name__ == "__main__":
    main()
