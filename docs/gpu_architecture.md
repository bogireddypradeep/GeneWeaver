
# GeneWeaver – GPU Acceleration Architecture

## 1. Overview

GeneWeaver is a GPU-Accelerated CRISPR Alignment Engine designed to perform DNA sequence alignment efficiently.

The current implementation uses the Smith-Waterman local alignment algorithm with Numba JIT optimization.

This document records the GPU hardware investigation, OpenCL environment verification, and proposed GPU acceleration architecture.

## 2. Hardware Environment

The development system uses the following hardware:

| Component | Specification |
|---|---|
| Laptop | ASUS Vivobook X1504ZA |
| Processor | Intel Core i5-1235U |
| GPU | Intel Iris Xe Graphics |
| GPU Driver | 31.0.101.4255 |
| Operating System | Windows 11 Home 64-bit |
| Python | 3.14.6 |

### GPU Compute Capabilities

The GPU was inspected through PyOpenCL.

| Property | Measured Value |
|---|---:|
| OpenCL Platform | Intel OpenCL HD Graphics |
| OpenCL Version | OpenCL 3.0 NEO |
| Compute Units | 80 |
| Reported Global Memory | 6.28 GB |
| Maximum Memory Allocation | 3213.9 MB |
| Local Memory | 64 KB |
| Maximum Workgroup Size | 512 |
| Maximum Work Item Dimensions | 512 × 512 × 512 |

Note: Intel Iris Xe is integrated graphics. Its reported global memory is GPU-accessible shared system memory, not dedicated VRAM.

## 3. GPU Computing Framework

PyOpenCL was selected for the initial GPU implementation.

Installed packages:

- PyOpenCL 2026.1.5
- NumPy 2.5.5

OpenCL provides a programming interface for executing parallel workloads on compatible computing devices.

PyOpenCL allows Python code to:

1. Discover OpenCL platforms and devices.
2. Create GPU execution contexts.
3. Allocate GPU buffers.
4. Compile OpenCL C kernels.
5. Execute parallel GPU workloads.
6. Transfer results back to Python.

## 4. GPU Environment Verification

The OpenCL environment was successfully detected.

Detected platform:

Intel(R) OpenCL HD Graphics

Detected device:

Intel(R) Iris(R) Xe Graphics

A basic GPU vector-addition kernel was compiled and executed successfully.

The kernel calculated:

C[i] = A[i] + B[i]

Test configuration:

- Array length: 1024
- Input data type: float32
- Input A: Sequential values from 0 to 1023
- Input B: Constant value 2

Result:

- GPU kernel compilation: Successful
- GPU execution: Successful
- Result validation: Passed

This confirms actual OpenCL GPU kernel execution on the Intel Iris Xe device.

## 5. Existing CPU Alignment Architecture

The current CPU implementation uses the Smith-Waterman local alignment algorithm.

Current optimization features:

- Numba JIT compilation.
- Rolling score rows.
- Full traceback matrix.
- Numeric DNA base encoding.
- IUPAC ambiguous nucleotide support.
- Conservative ambiguous-base substitution scoring.

The CPU implementation will remain the correctness baseline and fallback backend.

## 6. Proposed GPU Alignment Architecture

The proposed system uses a hybrid CPU-GPU architecture.

### Processing Pipeline

1. Read FASTA input.
2. Validate DNA sequences.
3. Encode nucleotide symbols.
4. Select CPU or GPU execution.
5. Execute Smith-Waterman alignment.
6. Reconstruct alignment results.
7. Return scores and alignment positions.

### CPU Backend

Technology: Numba

Responsibilities:

- Small sequence alignment workloads.
- CPU fallback.
- Reference implementation for correctness testing.
- Performance comparison.

### GPU Backend

Technology: PyOpenCL

Responsibilities:

- Parallel alignment computation.
- Batched sequence processing.
- GPU memory management.
- OpenCL kernel execution.
- Result transfer and validation.

## 7. GPU Parallelization Strategy

Smith-Waterman dynamic programming has dependencies between neighboring cells.

Each cell depends on:

- The cell above.
- The cell to the left.
- The upper-left diagonal cell.

Therefore, all cells cannot be calculated independently at the same time.

The proposed initial strategy is anti-diagonal wavefront parallelization.

Cells on the same anti-diagonal can be calculated concurrently after the previous anti-diagonal has completed.

### Proposed Optimization Stages

Stage 1: Implement a correct GPU Smith-Waterman kernel.

Stage 2: Introduce anti-diagonal parallel execution.

Stage 3: Process multiple independent sequence pairs in batches.

Stage 4: Evaluate tiled wavefront execution for larger sequences.

Stage 5: Optimize memory transfers and traceback storage.

## 8. GPU Memory Strategy

The GPU implementation will use OpenCL buffers for sequence data and intermediate results.

Proposed data:

- Encoded query sequences.
- Encoded reference sequences.
- Alignment score storage.
- Traceback information.
- Alignment result metadata.

The initial implementation will prioritize correctness and manageable memory usage.

Further optimization may introduce tiled computation and reduced intermediate storage.

## 9. Performance Evaluation Plan

GPU performance will be compared against the existing Numba CPU implementation.

Measurements will include:

- Kernel execution time.
- Host-to-device transfer time.
- Device-to-host transfer time.
- Total end-to-end alignment time.
- Memory consumption.
- Alignment correctness.
- Throughput for batched workloads.

Tests will cover multiple sequence lengths and batch sizes.

GPU acceleration will only be considered beneficial when measured end-to-end performance improves over the CPU baseline.

## 10. Technical Decisions

| Area | Decision |
|---|---|
| Alignment algorithm | Smith-Waterman |
| CPU acceleration | Numba JIT |
| GPU programming | OpenCL |
| Python GPU interface | PyOpenCL |
| GPU device | Intel Iris Xe |
| Initial parallelization | Anti-diagonal wavefront |
| Batch processing | Planned |
| CPU fallback | Retained |
| Correctness validation | CPU/GPU comparison |

## 11. Current Development Status

Completed:

- CPU Smith-Waterman implementation.
- Numba JIT optimization.
- IUPAC DNA validation.
- FASTA parser improvements.
- CPU correctness and edge-case tests.
- GPU hardware inspection.
- PyOpenCL installation.
- Intel OpenCL platform detection.
- Successful GPU vector-addition kernel execution.

Planned:

- GPU Smith-Waterman implementation.
- Anti-diagonal execution.
- Batched GPU alignment.
- CPU versus GPU performance benchmarks.
- GPU-specific correctness tests.

## 12. Conclusion

The development environment successfully supports OpenCL GPU computation through the Intel Iris Xe Graphics device.

PyOpenCL has been selected as the initial GPU programming interface for GeneWeaver.

The next development stage will implement and validate GPU-accelerated Smith-Waterman alignment while preserving the existing optimized CPU implementation.
