# GeneWeaver
## GPU-Accelerated CRISPR Alignment Engine

GeneWeaver is a Python-based DNA sequence alignment engine that implements the Smith–Waterman local alignment algorithm and explores CPU and GPU acceleration using Numba and OpenCL.

The project focuses on optimizing DNA sequence alignment through CPU compilation, GPU parallelization, tiled computation, memory reuse, and automatic CPU/GPU backend selection.

## Live Demo

**Try GeneWeaver online:**  
https://geneweaver-aapxftqflbeqzji6mjhhot.streamlit.app

The public Streamlit deployment provides DNA sequence alignment using the CPU (Numba) backend. GPU acceleration remains available in compatible local environments.

## Alignment Results

The following screenshot demonstrates a successful DNA sequence alignment using GeneWeaver.

![GeneWeaver Alignment Results](docs/images/geneweaver_alignment_results.png)

## Features

- Smith–Waterman local DNA sequence alignment.
- FASTA file parsing using Biopython.
- Support for all 15 standard IUPAC DNA nucleotide symbols.
- CPU acceleration using Numba.
- GPU acceleration using OpenCL.
- 16×16 and 16×32 tiled GPU implementations.
- GPU buffer reuse to reduce repeated memory allocation.
- Two-stage GPU maximum-score reduction.
- Automatic CPU/GPU backend selection based on sequence dimensions.
- CPU fallback when GPU initialization or execution raises a supported runtime error.
- Automated correctness and robustness tests.
- CPU and GPU performance benchmarking.

## System Architecture

GeneWeaver follows this processing flow:

1. DNA sequences are provided directly or loaded from FASTA files.
2. Input sequences are validated and normalized.
3. The automatic dispatcher evaluates the sequence dimensions.
4. The CPU or GPU alignment implementation is selected.
5. The Smith–Waterman algorithm computes the local alignment.
6. The alignment result is reconstructed and returned.

### Main Components

| Module | Responsibility |
|---|---|
| `alignment.py` | CPU Smith–Waterman implementation |
| `sequence_validation.py` | DNA sequence validation |
| `fasta_parser.py` | FASTA file parsing |
| `gpu_alignment.py` | Baseline OpenCL GPU implementation |
| `gpu_alignment_tiled.py` | 16×16 tiled GPU implementation |
| `gpu_alignment_tiled_32.py` | 16×32 tiled GPU implementation |
| `auto_alignment.py` | Automatic CPU/GPU dispatcher |

## Technologies Used

- Python
- NumPy
- Numba
- PyOpenCL
- OpenCL
- Biopython
- Pytest

## Hardware Environment

Development and benchmarking were performed on:

- Processor: Intel Core i5-1235U
- GPU: Intel Iris Xe Graphics
- Operating System: Windows 11
- GPU programming platform: OpenCL

Performance and dispatcher thresholds are hardware-dependent.

## Installation

Clone the repository:

```bash
git clone https://github.com/bogireddypradeep/GeneWeaver.git
cd GeneWeaver
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest -q
```

The final development test suite completed successfully with 130 passing tests.

## Benchmarking

GeneWeaver includes benchmark scripts for:

- CPU versus GPU alignment performance.
- GPU tile-size comparison.
- CPU/GPU crossover analysis.
- Asymmetric sequence performance.
- Automatic dispatcher validation.
- Timing stability and GPU robustness.

Example:

```bash
python -m benchmarks.benchmark_day20_gpu_robustness
```

## Automatic Backend Selection

The automatic dispatcher uses two conditions:

- Alignment matrix size must be at least 25,000,000 cells.
- The shorter input sequence must contain at least 2,500 bases.

When both conditions are satisfied, the 16×32 GPU implementation is selected. Otherwise, the CPU implementation is used.

These thresholds were experimentally evaluated on the development hardware and are not universal GPU performance settings.

## Performance Results

The following results were measured on an Intel Core i5-1235U system with Intel Iris Xe Graphics using OpenCL.

Benchmark methodology:
- 15 repetitions per implementation.
- Randomized execution order.
- Median execution time reported.
- CPU, GPU 16×32, and automatic dispatcher compared.
- Exact alignment correctness verified.

| Sequence dimensions | CPU (ms) | GPU 16×32 (ms) | AUTO (ms) | AUTO backend |
|---|---:|---:|---:|---|
| 5000 × 5000 | 248.054 | 192.329 | 188.844 | GPU |
| 3000 × 8333 | 252.638 | 186.793 | 187.096 | GPU |
| 1000 × 25000 | 254.229 | 270.350 | 251.607 | CPU |

The GPU implementation performed better for the two tested balanced and moderately asymmetric workloads. The CPU implementation performed better for the highly asymmetric workload.

These measurements are specific to the development hardware and benchmark conditions. They should not be interpreted as universal performance guarantees.

### Benchmark Performance Graph

![GeneWeaver CPU and GPU benchmark comparison](docs/images/geneweaver_cpu_gpu_benchmark.png)

## Limitations

- GPU acceleration depends on compatible OpenCL hardware and drivers.
- Full score and traceback matrices require O(mn) memory.
- Final traceback reconstruction is performed on the CPU.
- Shared GPU resources and cached buffers have not been validated for concurrent calls.
- GeneWeaver implements sequence alignment; it is not a complete CRISPR guide-design or off-target prediction system.

## Project Status

The planned 20-day development phase has been completed.

The final automated test suite reports:

**130 passed**

The project includes CPU and GPU implementations, automated backend selection, performance benchmarks, and technical documentation.

## Repository

GitHub: https://github.com/bogireddypradeep/geneweaver