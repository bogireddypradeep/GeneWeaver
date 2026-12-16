# Day 18: Sequence Shape Sensitivity Benchmark

## 1. Objective

The objective of Day 18 was to investigate how sequence shape affects CPU and GPU Smith–Waterman alignment performance.

The benchmark compared different query and reference sequence lengths while keeping the alignment matrix size approximately constant at 25 million cells.

This experiment helps evaluate whether sequence length and sequence asymmetry influence the automatic CPU/GPU dispatcher.

## 2. Experimental Configuration

- GPU implementation: OpenCL 16×32 tiled kernel
- CPU implementation: Numba-optimized Smith–Waterman
- Automatic implementation: Shape-aware CPU/GPU dispatcher
- Sequence pairs: 8
- Repetitions per pair: 5
- Random seed: 1801
- Timing method: Median end-to-end execution time
- Execution order: Randomized
- Correctness validation: Exact comparison of alignment results

## 3. Dispatch Thresholds

The existing dispatcher uses the following thresholds:

- Minimum matrix cells: 25,000,000
- Minimum shorter sequence length: 2,500

GPU execution is selected only when both conditions are satisfied. Otherwise, CPU execution is selected.

## 4. Benchmark Results

| Query | Reference | CPU (ms) | GPU (ms) | AUTO (ms) | Faster |
|---:|---:|---:|---:|---:|---|
| 5,000 | 5,000 | 141.077 | 132.056 | 136.839 | GPU |
| 2,500 | 10,000 | 140.627 | 132.982 | 130.985 | GPU |
| 1,250 | 20,000 | 142.123 | 166.727 | 141.154 | CPU |
| 1,000 | 25,000 | 143.436 | 181.779 | 142.801 | CPU |
| 3,000 | 8,333 | 140.598 | 130.378 | 129.832 | GPU |
| 2,000 | 12,500 | 139.888 | 137.032 | 141.332 | GPU |
| 1,500 | 16,666 | 141.731 | 149.102 | 141.090 | CPU |
| 4,000 | 6,250 | 138.571 | 128.445 | 129.496 | GPU |

All eight test cases passed correctness validation.

## 5. Observations

1. GPU 16×32 was faster in 5 out of 8 cases.
2. CPU was faster in 3 out of 8 cases.
3. GPU performance was competitive for balanced and moderately asymmetric sequence pairs.
4. GPU performance decreased for highly asymmetric cases with shorter sequences of 1,000 and 1,250 bases.
5. At a shorter sequence length of 2,000, GPU was slightly faster, but the difference was small.
6. The automatic dispatcher selected the faster direct implementation in 7 out of 8 cases.

## 6. Analysis

The experiment indicates that matrix size alone does not fully explain CPU/GPU performance.

Sequence shape also influences execution performance. In particular, highly asymmetric sequence pairs can reduce the benefit of GPU execution, even when the total matrix size is approximately 25 million cells.

The existing shorter-sequence threshold of 2,500 bases provides a conservative way to avoid GPU execution in cases where GPU performance may be less predictable.

The 2,000-base case showed a small GPU advantage. However, a single benchmark result is insufficient evidence to lower the dispatch threshold.

## 7. Conclusion

Day 18 demonstrated that sequence shape is an important factor in CPU/GPU alignment performance.

The existing shape-aware dispatcher performed well, selecting the faster direct implementation in 7 out of 8 benchmark cases.

The current dispatch thresholds were retained because the results do not provide sufficient evidence for changing them.

All benchmark correctness checks passed successfully.