# GeneWeaver – Day 20: CPU/GPU Dispatcher Robustness Testing

## 1. Objective

The objective of Day 20 was to evaluate the correctness and robustness of the automatic CPU/GPU dispatcher under different sequence lengths and matrix sizes.

The testing focused on:
- Very small sequences.
- Balanced and asymmetric sequences.
- Matrix sizes near the GPU dispatch threshold.
- Shorter-sequence lengths near the dispatch threshold.
- Consistency between CPU, GPU, and AUTO alignment results.

## 2. Experimental Environment

- Operating System: Windows 11
- Processor: Intel Core i5-1235U
- GPU: Intel Iris Xe Graphics
- Python: 3.14.6
- GPU Framework: OpenCL
- GPU Kernel: 16×32 tiled alignment
- Random Seed: 2001

## 3. Existing Dispatcher Configuration

The existing automatic dispatcher uses two conditions:

| Parameter | Threshold |
|---|---:|
| Minimum matrix cells | 25,000,000 |
| Minimum shorter sequence | 2,500 bases |

Both conditions must be satisfied before GPU execution is selected.

If GPU execution raises RuntimeError, the dispatcher falls back to CPU execution.

No dispatcher thresholds were modified during Day 20.

## 4. Test Configuration

Eight sequence pairs were evaluated.

| Query × Reference | Test description |
|---|---|
| 100 × 100 | Very small balanced |
| 500 × 500 | Small balanced |
| 2499 × 10000 | Shorter sequence below threshold |
| 2500 × 9995 | Matrix just below threshold |
| 4999 × 4999 | Matrix exactly at threshold |
| 3000 × 8333 | Moderately asymmetric |
| 5000 × 5000 | Large balanced |
| 1000 × 25000 | Highly asymmetric |

Each sequence pair was generated deterministically using random DNA bases and a shared matching region.

## 5. Benchmark Results

The following table presents the measured execution times in milliseconds.

| Sequence shape | AUTO backend | CPU (ms) | GPU (ms) | AUTO (ms) |
|---|---|---:|---:|---:|
| 100 × 100 | CPU | 0.287 | 5.995 | 0.218 |
| 500 × 500 | CPU | 2.783 | 16.590 | 3.209 |
| 2499 × 10000 | CPU | 252.201 | 209.828 | 286.473 |
| 2500 × 9995 | CPU | 261.784 | 197.839 | 271.564 |
| 4999 × 4999 | GPU | 264.597 | 203.720 | 209.961 |
| 3000 × 8333 | GPU | 277.796 | 213.298 | 210.283 |
| 5000 × 5000 | GPU | 272.263 | 194.690 | 282.566 |
| 1000 × 25000 | CPU | 340.181 | 319.502 | 262.079 |

**Timing note:** These are single-run measurements, not repeated statistical benchmarks. They are exploratory observations and should not be interpreted as stable performance comparisons.

## 6. Correctness Validation

All eight test cases completed successfully.

The following comparisons were performed:

1. CPU alignment results were compared with direct GPU results.
2. AUTO alignment results were compared with CPU results.
3. AUTO results were also compared with GPU results whenever direct GPU execution succeeded.

All alignment results matched exactly.

- CPU/GPU correctness: Passed in 8/8 cases.
- CPU/AUTO correctness: Passed in 8/8 cases.
- Direct GPU execution: Passed in 8/8 cases.
- GPU RuntimeError observed: None.

The existing unit tests separately validate CPU fallback behavior when GPU execution raises RuntimeError.

## 7. Observations

1. The dispatcher selected CPU for small sequence pairs.
2. The dispatcher correctly selected CPU when the shorter sequence was below 2,500 bases.
3. The dispatcher correctly selected CPU when the matrix contained fewer than 25 million cells.
4. The dispatcher selected GPU when both thresholds were satisfied.
5. Direct GPU results matched CPU results across all tested sequence shapes.
6. AUTO produced correct alignment results for balanced and asymmetric sequences.

Some individual GPU timings were lower than CPU timings even when AUTO selected CPU. However, these observations come from single measurements and do not provide sufficient evidence to change the dispatch thresholds.

## 8. Conclusion

Day 20 successfully validated the correctness of GeneWeaver's automatic CPU/GPU dispatcher across eight different sequence configurations.

The real Intel Iris Xe GPU completed all tested alignments without execution errors. CPU, GPU, and AUTO implementations produced matching alignment results.

The existing dispatcher thresholds were retained because further repeated performance measurements are required before making optimization decisions.

The complete project test suite also passed with 130 tests.

**Day 20 Status: Completed.**