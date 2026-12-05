# Day 11: GPU Memory Optimization and Data Transfer Reduction

## 1. Objective

The objective of Day 11 was to reduce GPU-to-CPU data transfer in the tiled Smith–Waterman implementation.

Previously, the implementation copied the complete score matrix and traceback matrix from GPU memory to host memory. This introduced unnecessary transfer overhead because the CPU only needed the maximum alignment score and its matrix position to begin traceback.

The optimization moves global maximum-score detection onto the GPU using a two-stage parallel reduction.

## 2. Existing Architecture

The tiled GPU implementation uses:

- OpenCL for GPU computation.
- 16 × 16 workgroups for tiled Smith–Waterman alignment.
- Anti-diagonal tile scheduling to preserve dynamic programming dependencies.
- Reusable GPU buffers to reduce repeated allocation overhead.
- CPU traceback to reconstruct the final alignment.

Before Day 11, the implementation transferred both complete matrices to the host:

| Matrix | Data type | Size at sequence length 2,000 |
|---|---|---:|
| Score matrix | int32 | 16,016,004 bytes |
| Traceback matrix | uint8 | 4,004,001 bytes |
| Total | | 20,020,005 bytes |

## 3. Two-Stage GPU Reduction

Two OpenCL kernels were introduced.

### Stage 1: Partial reduction

`reduce_score_partials`

- Processes the flattened score matrix in groups of 256 elements.
- Each workgroup finds its maximum score and corresponding index.
- Uses local memory for parallel reduction.
- Resolves equal-score ties by selecting the smallest flattened index.
- Writes one partial score/index pair per workgroup.

### Stage 2: Final reduction

`reduce_final_result`

- Processes the partial results.
- Finds the global maximum score.
- Selects the smallest flattened index when multiple positions share the maximum score.
- Writes the final score/index pair into an 8-byte GPU buffer.

The smallest flattened index preserves the CPU implementation's row-major first-maximum behavior.

## 4. Updated Data Transfer

After the optimization, the GPU transfers only:

1. The final maximum score and flattened index: 8 bytes.
2. The complete traceback matrix: 4,004,001 bytes for two sequences of length 2,000.

| Measurement | Before Day 11 | After Day 11 |
|---|---:|---:|
| Score matrix transfer | 16,016,004 bytes | 0 bytes |
| Final result transfer | Not separate | 8 bytes |
| Traceback transfer | 4,004,001 bytes | 4,004,001 bytes |
| Total output transfer | 20,020,005 bytes | 4,004,009 bytes |

This eliminates approximately 16 MB of score-matrix transfer, a reduction of approximately 80% in total output transfer volume.

The score matrix is still maintained in GPU memory because the dynamic programming and reduction kernels require it.

## 5. Buffer Management

The implementation maintains reusable OpenCL buffers for:

- Query sequence.
- Reference sequence.
- Score matrix.
- Traceback matrix.
- Partial reduction results.
- Final reduction result.

Buffers are reused when their existing capacities are sufficient. They are reallocated when required capacity increases or the OpenCL context changes.

GPU-side buffer initialization uses `enqueue_fill_buffer`.

The implementation does not allocate a full host-side score matrix for the final result.

## 6. Correctness Validation

The following checks were performed:

- CPU and tiled GPU alignment results match.
- Custom scoring tests pass.
- Ambiguous IUPAC nucleotide handling remains consistent.
- First-maximum tie-breaking is preserved.
- Zero-score alignments return correctly.
- Randomized sequence tests pass.
- Both reduction kernels compile and execute on Intel Iris Xe Graphics.

Test results:

| Test suite | Result |
|---|---:|
| Tiled GPU tests | 24 passed |
| Complete project test suite | 86 passed |

The complete test suite finished in 1.18 seconds.

## 7. Performance Benchmark

The benchmark compares:

- CPU Smith–Waterman.
- Original anti-diagonal GPU implementation.
- Optimized tiled GPU implementation.

Each benchmark uses identical generated sequences for all implementations, one warm-up, and three timed repetitions. The median execution time is reported.

### Benchmark Run 1

| Length | CPU (ms) | Original GPU (ms) | Tiled GPU (ms) |
|---:|---:|---:|---:|
| 100 | 0.254 | 26.372 | 3.077 |
| 250 | 0.484 | 64.084 | 5.672 |
| 500 | 1.744 | 126.462 | 10.734 |
| 1,000 | 6.231 | 253.382 | 20.662 |
| 2,000 | 22.726 | 512.536 | 46.751 |

### Benchmark Run 2

| Length | CPU (ms) | Original GPU (ms) | Tiled GPU (ms) |
|---:|---:|---:|---:|
| 100 | 0.093 | 27.058 | 3.175 |
| 250 | 0.497 | 65.806 | 6.461 |
| 500 | 1.748 | 135.769 | 12.820 |
| 1,000 | 5.847 | 257.593 | 20.953 |
| 2,000 | 22.966 | 518.960 | 47.051 |

All benchmark comparisons passed CPU/GPU correctness checks.

### Performance Observation

At sequence length 2,000:

- Day 10 tiled GPU baseline: 81.243 ms.
- Day 11 benchmark run 1: 46.751 ms.
- Day 11 benchmark run 2: 47.051 ms.

The two Day 11 runs are consistent at this input size. Their measured times are approximately 42% lower than the Day 10 baseline.

This comparison is indicative rather than a controlled performance guarantee because the measurements were collected in separate runs.

The CPU remains faster than the tiled GPU at every tested sequence length.

## 8. Limitations

- The complete traceback matrix is still transferred from GPU to CPU.
- Traceback reconstruction remains CPU-based.
- Two additional reduction kernel launches introduce execution overhead.
- Small inputs remain dominated by GPU launch and synchronization overhead.
- Performance depends on the OpenCL driver, GPU hardware, workload, and system conditions.
- The benchmark measures end-to-end function execution, not isolated reduction-kernel or transfer latency.

## 9. Conclusion

Day 11 introduced a two-stage GPU parallel reduction that eliminates the need to transfer the complete score matrix to the CPU.

The optimization preserves CPU/GPU alignment equivalence and reduces output transfer volume by approximately 80% for the tested 2,000-base case.

The measured tiled GPU execution time improved relative to the Day 10 baseline, while the CPU remained faster on the tested Intel Iris Xe system.

This provides a more efficient hybrid CPU/GPU architecture and establishes a foundation for further GPU-side traceback and synchronization optimizations.

**Day 11 status: Implementation and benchmark validation completed.**