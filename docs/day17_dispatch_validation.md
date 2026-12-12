
# Day 17 – CPU/GPU Dispatcher Boundary Validation

## 1. Objective

The objective of Day 17 was to validate the shape-aware CPU/GPU
dispatcher introduced on Day 16.

The experiment investigated whether the existing dispatch thresholds
correctly identify workloads that benefit from GPU acceleration.

## 2. Existing Dispatcher Configuration

The dispatcher uses two conditions:

- Minimum matrix cells: 25,000,000
- Minimum shorter sequence length: 2,500 bases

The GPU 16x32 implementation is selected only when both conditions
are satisfied.

If GPU execution raises RuntimeError, the dispatcher falls back
to the CPU implementation.

## 3. Benchmark Configuration

- Benchmark file: `benchmarks/benchmark_dispatch_validation.py`
- Sequence pairs: 9
- Repetitions: 5
- Timing metric: Median end-to-end execution time
- Execution order: Randomized
- Sequence generation: Deterministic DNA sequences
- Correctness: CPU, GPU and AUTO results compared

The experiment covered threshold-boundary cases, balanced sequences,
moderately asymmetric sequences and highly asymmetric sequences.

## 4. Benchmark Results

| Query | Reference | CPU (ms) | GPU 16x32 (ms) | Faster |
|---:|---:|---:|---:|---|
| 2,499 | 10,000 | 487.823 | 293.695 | GPU |
| 2,500 | 10,000 | 497.177 | 319.385 | GPU |
| 2,501 | 10,000 | 276.831 | 210.582 | GPU |
| 5,000 | 5,000 | 272.619 | 210.984 | GPU |
| 3,500 | 7,500 | 312.273 | 220.532 | GPU |
| 3,000 | 9,000 | 297.300 | 214.988 | GPU |
| 1,000 | 25,000 | 254.225 | 287.172 | CPU |
| 1,500 | 20,000 | 316.675 | 279.229 | GPU |
| 2,000 | 15,000 | 309.465 | 237.477 | GPU |

## 5. Observations

1. GPU was faster in 8 out of 9 benchmark cases.
2. CPU was faster for the 1,000 x 25,000 highly asymmetric case.
3. GPU was faster for the 1,500 x 20,000 and 2,000 x 15,000 cases.
4. The 2,499 x 10,000 case showed a GPU advantage even though the
   shorter sequence was below the existing 2,500-base threshold.
5. The results suggest that the current shorter-sequence threshold
   may be conservative.

## 6. Correctness and Testing

All nine benchmark cases passed result-equivalence checks between
CPU, GPU 16x32 and AUTO implementations.

The complete automated test suite also passed:

- Total tests: 119
- Passed: 119
- Failed: 0
- Execution time: 2.40 seconds

## 7. Analysis

The experiment indicates that sequence shape affects CPU/GPU
performance.

A shorter-sequence threshold of 2,500 bases may reject some workloads
that benefit from GPU execution.

However, the results are not sufficient to establish a new universal
threshold. Day 16 and Day 17 measurements show that moderately
asymmetric workloads can behave differently across experiments.

The AUTO timing is the end-to-end dispatcher measurement. It should
not be interpreted as an independent implementation or as proof that
the dispatcher always selects the fastest backend.

## 8. Decision

The existing dispatcher thresholds are retained for now:

- `GPU_32_MIN_CELLS = 25_000_000`
- `GPU_32_MIN_SHORTER_SEQUENCE = 2_500`

Further repeated experiments are required before modifying the
production dispatch policy.

## 9. Conclusion

Day 17 validated the correctness of the shape-aware CPU/GPU dispatcher
across nine additional sequence configurations.

The benchmark demonstrated GPU advantages in most tested cases,
including some moderately asymmetric workloads below the existing
shorter-sequence threshold.

The current dispatcher remains unchanged pending further validation.
The results provide a basis for more detailed performance analysis
and future dispatch-policy improvements.
