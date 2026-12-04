# GeneWeaver – GPU Performance Analysis

## Day 10: GPU Performance Profiling and Bottleneck Analysis

### 1. Objective

The objective of Day 10 was to profile the tiled GPU Smith–Waterman implementation, measure individual execution stages, compare CPU and GPU performance, and identify the major performance bottlenecks.

The analysis uses the Intel Iris Xe integrated GPU and the existing Numba-optimized CPU implementation.

### 2. Hardware and Software Environment

| Component | Configuration |
|---|---|
| Processor | Intel Core i5-1235U |
| GPU | Intel Iris Xe Graphics |
| OpenCL platform | Intel OpenCL |
| OpenCL version | OpenCL 3.0 NEO |
| Graphics driver | 31.0.101.4255 |
| Operating system | Windows 11 64-bit |
| GPU programming framework | PyOpenCL |
| CPU optimization | Numba JIT |
| GPU tile size | 16 × 16 |

### 3. Profiling Methodology

A standalone profiling script, `benchmarks/profile_gpu_stages.py`, was developed.

The profiler uses a separate OpenCL command queue with profiling enabled. This allows individual GPU command execution times to be collected using OpenCL event timestamps without modifying the production GPU implementation.

The following stages were measured:

- **Prepare:** Sequence encoding and host-side data preparation.
- **H2D:** Host-to-device sequence transfers.
- **Buffer:** GPU buffer initialization and reset operations.
- **Kernel:** Sum of individual tiled GPU kernel execution durations.
- **Kernel span:** Time from the first kernel event start to the last kernel event completion, including gaps between kernel executions.
- **D2H:** Device-to-host score and traceback matrix transfers.
- **Traceback:** CPU-side maximum-score identification and alignment reconstruction.
- **Command interval:** Wall-clock interval covering GPU command submission and synchronization, starting immediately before the first H2D enqueue and ending after `queue.finish()`.

Each profiling measurement represents the median of five runs after GPU warm-up.

CPU and full GPU function timings were also measured using the same deterministic sequence generator and sequence lengths.

### 4. GPU Stage Profiling Results

All timings are in milliseconds.

| Length | Prepare | H2D | Buffer | Kernel | Kernel span | D2H | Traceback | Command interval |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.058 | 0.007 | 0.007 | 0.294 | 0.308 | 0.007 | 0.216 | 5.908 |
| 250 | 0.097 | 0.007 | 0.012 | 0.731 | 0.765 | 0.013 | 0.481 | 11.727 |
| 500 | 0.175 | 0.008 | 0.029 | 1.557 | 1.627 | 0.027 | 1.142 | 22.611 |
| 1000 | 0.332 | 0.008 | 0.100 | 3.528 | 3.746 | 0.160 | 4.062 | 42.161 |
| 2000 | 0.709 | 0.009 | 0.653 | 10.939 | 11.382 | 1.775 | 17.642 | 92.503 |

**Important measurement note:** The command interval is not the full GPU function runtime. It excludes sequence preparation, buffer retrieval, program/kernel creation, and CPU traceback reconstruction. The individual event durations are device-side measurements, while the command interval includes host submission and synchronization overhead.

### 5. CPU vs Full GPU Performance

The following table compares the median wall-clock execution time of the complete CPU and GPU alignment functions.

| Sequence Length | CPU (ms) | Full GPU (ms) | GPU Slowdown |
|---:|---:|---:|---:|
| 100 | 0.132 | 4.118 | 31.2× |
| 250 | 0.712 | 9.379 | 13.2× |
| 500 | 2.573 | 17.617 | 6.8× |
| 1000 | 9.656 | 36.383 | 3.8× |
| 2000 | 40.909 | 81.243 | 2.0× |

Both implementations used the same input sequences. CPU timings include the complete `smith_waterman()` call, and GPU timings include the complete `smith_waterman_gpu_tiled()` call.

### 6. GPU Kernel Launch Analysis

The tiled implementation uses 16 × 16 workgroups and schedules tile anti-diagonals.

For square sequences, the number of tile anti-diagonal kernel launches is:

`2 × ceil(sequence_length / 16) - 1`

| Sequence Length | Tile Anti-diagonal Launches |
|---:|---:|
| 100 | 13 |
| 250 | 31 |
| 500 | 63 |
| 1000 | 125 |
| 2000 | 249 |

Tiled scheduling reduces the number of kernel launches compared with the original cell-level anti-diagonal implementation. However, synchronization between dependent tile anti-diagonals still introduces execution overhead.

### 7. Identified Performance Bottlenecks

#### 7.1 Kernel Launch and Synchronization Overhead

The tiled GPU implementation requires multiple sequential kernel launches. Each tile anti-diagonal depends on the completion of preceding anti-diagonals.

This creates scheduling and synchronization overhead, particularly for smaller sequences.

#### 7.2 GPU Buffer Operations

Buffer initialization and reset operations become more expensive as the alignment matrix grows.

At sequence length 2000, buffer operations take 0.653 ms in the profiling measurements.

#### 7.3 Device-to-Host Transfers

The GPU must transfer the score and traceback matrices back to host memory.

D2H transfer time increases to 1.775 ms at sequence length 2000.

#### 7.4 CPU Traceback Reconstruction

The GPU calculates alignment scores and traceback directions, but the final alignment is reconstructed on the CPU.

At sequence length 2000, traceback reconstruction takes 17.642 ms, making it an important component of total execution time.

#### 7.5 Integrated GPU Hardware

The Intel Iris Xe is an integrated GPU that shares system memory with the CPU. The overhead of command submission, synchronization, and data movement can reduce the benefits of GPU parallelism for this workload.

### 8. Performance Analysis

The optimized CPU implementation remains faster than the tiled GPU implementation for every tested sequence length.

However, the relative performance gap decreases as sequence length increases:

- At length 100, GPU execution is approximately 31.2 times slower.
- At length 500, GPU execution is approximately 6.8 times slower.
- At length 1000, GPU execution is approximately 3.8 times slower.
- At length 2000, GPU execution is approximately 2 times slower.

This indicates that GPU performance becomes more competitive as the workload grows, but the current implementation does not outperform the Numba CPU implementation on the tested hardware.

### 9. Potential Future Optimizations

The profiling results suggest several possible optimization directions:

1. Reduce the number of kernel launches through improved tile scheduling.
2. Investigate more efficient GPU-side traceback reconstruction.
3. Reduce unnecessary device-to-host data transfers.
4. Optimize buffer initialization and memory management.
5. Evaluate larger tile sizes and alternative workgroup configurations.
6. Investigate a hybrid CPU-GPU strategy that assigns workloads according to sequence length.

These are future optimization opportunities, not changes implemented during Day 10.

### 10. Conclusion

Day 10 established a profiling workflow for GeneWeaver's tiled GPU Smith–Waterman implementation.

The profiler measures host-to-device transfers, GPU buffer operations, kernel execution, device-to-host transfers, and CPU traceback reconstruction.

The measurements confirm that the GPU implementation is functionally correct but remains slower than the optimized CPU implementation on the Intel Iris Xe platform.

The results provide a measurable foundation for future GPU optimization work and help identify where execution time is being spent.

**Day 10 Status:** GPU profiling completed, CPU/GPU comparison completed, and performance bottlenecks identified.