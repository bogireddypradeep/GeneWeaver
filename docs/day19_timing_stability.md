# Day 19: CPU/GPU Timing Stability Analysis

## 1. Objective

The objective of Day 19 was to evaluate the timing stability of the GeneWeaver CPU and GPU alignment implementations.

The experiment measured execution-time variation across repeated benchmark runs and compared the performance of CPU, GPU 16×32, and the automatic dispatcher.

## 2. Experimental Configuration

- CPU implementation: Numba-optimized Smith–Waterman
- GPU implementation: OpenCL 16×32 tiled kernel
- Automatic implementation: Shape-aware CPU/GPU dispatcher
- Sequence pairs: 3
- Repetitions: 15 per implementation per sequence pair
- Random seed: 1901
- Timing method: End-to-end execution time
- Execution order: Randomized
- Variability metrics: Median, minimum, maximum, population standard deviation, and coefficient of variation.

## 3. Dispatch Thresholds

The existing dispatcher thresholds were retained:

- Minimum matrix cells: 25,000,000
- Minimum shorter sequence length: 2,500

GPU execution is selected only when both conditions are satisfied.

## 4. Benchmark Results

| Sequence Shape | CPU Median (ms) | GPU Median (ms) | AUTO Median (ms) | Faster |
|---|---:|---:|---:|---|
| 5000 × 5000 | 248.054 | 192.329 | 188.844 | GPU |
| 3000 × 8333 | 252.638 | 186.793 | 187.096 | GPU |
| 1000 × 25000 | 254.229 | 270.350 | 251.607 | CPU |

## 5. Timing Stability Results

The coefficient of variation (CV) was used to measure execution-time variability.

| Sequence Shape | CPU CV (%) | GPU CV (%) | AUTO CV (%) |
|---|---:|---:|---:|
| 5000 × 5000 | 2.14 | 3.92 | 2.80 |
| 3000 × 8333 | 3.05 | 4.30 | 3.62 |
| 1000 × 25000 | 2.84 | 3.20 | 2.48 |

The coefficient of variation was calculated using:

CV = (Population Standard Deviation / Mean Execution Time) × 100

## 6. Observations

1. GPU execution was faster for balanced and moderately asymmetric sequences.
2. GPU performance improved by 22.46% for the 5000 × 5000 sequence pair.
3. GPU performance improved by 26.06% for the 3000 × 8333 sequence pair.
4. CPU execution was 6.34% faster for the highly asymmetric 1000 × 25000 sequence pair.
5. All measured CV values were between 2.14% and 4.30%.
6. The automatic dispatcher selected the faster direct implementation in all three tested cases.
7. All alignment correctness checks passed.

## 7. Analysis

The results indicate that CPU and GPU execution times remained relatively consistent during the tested benchmark runs.

GPU execution provided a clear performance advantage for balanced and moderately asymmetric sequence pairs. However, the CPU performed better for the highly asymmetric sequence pair.

The automatic dispatcher correctly selected the implementation with the lower median execution time in all three tested cases.

The results support retaining the existing shape-aware dispatch thresholds. However, additional sequence sizes and repeated experiments would be required before considering threshold changes.

## 8. Conclusion

Day 19 evaluated the timing stability of the GeneWeaver alignment implementations using repeated benchmark measurements.

The experiment demonstrated relatively low timing variation and confirmed that the existing shape-aware dispatcher performed correctly for all three tested sequence shapes.

All correctness checks passed, and the existing CPU/GPU dispatch thresholds were retained without modification.