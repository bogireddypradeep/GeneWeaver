
# GeneWeaver – GPU Performance Analysis

## 1. Overview

This document records GPU profiling, optimization experiments, and performance measurements for GeneWeaver's Smith-Waterman sequence alignment engine.

Hardware:
- CPU: Intel Core i5-1235U
- GPU: Intel Iris Xe Graphics
- OpenCL: OpenCL 3.0 NEO
- GPU compute units: 80
- GPU local memory: 64 KB
- Maximum work-group size: 512

The CPU implementation uses Numba-optimized Smith-Waterman alignment. GPU implementations use OpenCL.

## 2. Baseline GPU Performance

The original GPU implementation uses anti-diagonal parallel execution.

The tiled GPU implementation uses 16x16 tiles to improve memory locality and reduce global synchronization overhead.

### Day 11 benchmark

End-to-end execution time:

| Sequence length | CPU (ms) | Original GPU (ms) | Tiled GPU 16x16 (ms) |
|---:|---:|---:|---:|
| 100 | 0.093 | 27.058 | 3.175 |
| 250 | 0.497 | 65.806 | 6.461 |
| 500 | 1.748 | 135.769 | 12.820 |
| 1,000 | 5.847 | 257.593 | 20.953 |
| 2,000 | 22.966 | 518.960 | 47.051 |

The tiled implementation substantially reduced GPU execution time compared with the original anti-diagonal implementation.

However, CPU execution remained faster at all tested sequence lengths.

## 3. GPU Memory Transfer Optimization – Day 11

The original reduction approach transferred the complete score matrix to the host for maximum-score identification.

Day 11 introduced two-stage GPU parallel reduction:

1. `reduce_score_partials`
2. `reduce_final_result`

Each workgroup processes 256 score entries.

The first stage calculates partial maximum scores and their indices. The second stage combines the partial results and identifies the final maximum.

### Transfer optimization

For sequence length 2,000:

| Transfer approach | Data transferred |
|---|---:|
| Previous approach | 20,020,005 bytes |
| Optimized approach | 4,004,009 bytes |

This represents approximately 80% less output transfer data.

The optimized implementation also uses reusable GPU buffers for query, reference, score, traceback, partial reduction, and final result data.

## 4. GPU Kernel Profiling – Day 12

The GPU profiler measures execution stages separately, including:
- Host preparation
- Host-to-device transfer
- Buffer initialization
- Kernel execution
- Kernel execution span
- Total profiled execution

The profiler uses an OpenCL profiling-enabled command queue.

### Local-memory optimization

The 16x16 tiled kernel was modified to calculate tile scores in local memory.

Implementation characteristics:
- Local score storage: `__local int tile_scores[17][17]`
- Tile dimensions: 16x16
- Local anti-diagonal computation
- Synchronization barriers between anti-diagonals
- Global-memory writeback after tile computation

At sequence length 2,000:

| Metric | Before | After |
|---|---:|---:|
| Kernel execution | 11.992 ms | 10.177 ms |
| Kernel execution span | 12.483 ms | 10.751 ms |

Kernel execution time decreased by approximately 15.1%.

However, end-to-end performance did not improve consistently. This demonstrates that faster kernel execution does not necessarily produce faster complete application execution.

## 5. Experimental 16x32 GPU Tile

A separate experimental implementation was created:

`src/gpu_alignment_tiled_32.py`

Its configuration:
- Tile rows: 16
- Tile columns: 32
- Workgroup size: 512 work-items
- Local score storage: 17x33 integers
- Local anti-diagonal iterations: 47
- Two-stage GPU reduction
- Separate program and buffer caches

The implementation was designed to reduce the number of tile-level global synchronization stages.

The original 16x16 implementation remains unchanged.

### Correctness verification

Test file:

`tests/test_gpu_alignment_tiled_32.py`

Results:
- 26 tests passed.
- Basic and edge-case alignment verified.
- Randomized sequences verified.
- Custom scoring verified.
- Ambiguous DNA bases verified.
- Deterministic maximum selection verified.
- Zero-score alignment verified.
- Empty-sequence validation verified.

All tested results matched the CPU implementation.

## 6. Day 12 Tile-Size Benchmark

Benchmark file:

`benchmarks/benchmark_cpu_gpu_tile_sizes.py`

Compared implementations:
1. CPU baseline
2. Original anti-diagonal GPU
3. Tiled GPU 16x16
4. Experimental tiled GPU 16x32

Methodology:
- Sequence lengths: 100, 250, 500, 1,000, and 2,000.
- Five measurements per implementation.
- Median end-to-end execution time.
- Identical input sequences across implementations.
- One warmup call per implementation.
- Complete alignment-result comparison against the CPU result.

### Benchmark Run 1

| Length | CPU (ms) | Original GPU (ms) | GPU 16x16 (ms) | GPU 16x32 (ms) | 16x32 speedup |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.087 | 26.124 | 3.106 | 2.636 | 1.18x |
| 250 | 0.417 | 68.324 | 6.046 | 4.809 | 1.26x |
| 500 | 1.612 | 132.406 | 11.231 | 8.433 | 1.33x |
| 1,000 | 6.137 | 288.679 | 22.486 | 19.902 | 1.13x |
| 2,000 | 27.929 | 615.412 | 51.134 | 41.192 | 1.24x |

### Benchmark Run 2

| Length | CPU (ms) | Original GPU (ms) | GPU 16x16 (ms) | GPU 16x32 (ms) | 16x32 speedup |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.119 | 27.575 | 3.357 | 2.736 | 1.23x |
| 250 | 0.522 | 65.322 | 7.018 | 5.150 | 1.36x |
| 500 | 1.527 | 131.672 | 11.943 | 8.709 | 1.37x |
| 1,000 | 5.797 | 262.541 | 21.397 | 17.618 | 1.21x |
| 2,000 | 22.705 | 515.680 | 44.563 | 36.571 | 1.22x |

### Results

The experimental 16x32 implementation was faster than 16x16 in all ten comparisons across both runs.

Observed speedup range:

- Minimum: 1.13x
- Maximum: 1.37x

At sequence length 2,000, the second run measured:
- 16x16: 44.563 ms
- 16x32: 36.571 ms

This is approximately an 18% reduction in end-to-end execution time.

The CPU implementation remained faster than both tiled GPU implementations at every tested sequence length.

## 7. Performance Interpretation

The 16x32 implementation shows a consistent improvement over the 16x16 implementation in the two benchmark runs.

However:
- The benchmark covers only five sequence lengths.
- The measurements were taken on one Intel Iris Xe system.
- Only two benchmark runs have been completed.
- End-to-end latency includes host processing, memory transfers, kernel launches, GPU synchronization, and traceback.
- The GPU implementations have not yet demonstrated an end-to-end speed advantage over the CPU baseline.

The results support further investigation of the 16x32 configuration but do not establish that it is optimal for all sequence lengths or hardware.

## 8. Current Optimization Status

| Component | Status |
|---|---|
| CPU Numba baseline | Implemented |
| Original OpenCL GPU alignment | Implemented |
| 16x16 tiled GPU | Implemented |
| GPU reusable buffers | Implemented |
| Two-stage GPU reduction | Implemented |
| Local-memory 16x16 experiment | Implemented |
| Experimental 16x32 tiled GPU | Implemented |
| 16x32 correctness tests | 26 passed |
| Tile-size benchmark | Completed twice |
| 16x32 production promotion | Pending further validation |

## 9. Next Optimization Directions

Potential future work:
1. Repeat tile-size benchmarks under controlled conditions.
2. Investigate workgroup occupancy and local-memory utilization.
3. Explore additional tile dimensions.
4. Reduce kernel launch and host-side overhead.
5. Evaluate performance on larger sequences.
6. Compare performance across different OpenCL devices.

The production implementation should only change after correctness, reproducibility, and end-to-end performance have been evaluated.

## 10. Conclusion

Day 12 investigated local-memory optimization and larger GPU tile dimensions.

The local-memory experiment improved measured kernel execution time, but did not consistently improve end-to-end performance.

The separate 16x32 implementation passed all 26 correctness tests and outperformed the 16x16 implementation in both benchmark runs.

This makes 16x32 a promising optimization candidate. Further validation is required before replacing the existing implementation.

The CPU implementation remains the fastest measured option on the current hardware.
