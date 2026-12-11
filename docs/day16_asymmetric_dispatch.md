
# Day 16 - Shape-Aware CPU/GPU Dispatch

## Objective

Investigate whether alignment matrix size alone is sufficient for selecting between CPU and GPU Smith-Waterman implementations.

The experiment compares:
- CPU Smith-Waterman
- GPU tiled 16x32
- Automatic CPU/GPU dispatcher

The benchmark tests balanced and asymmetric sequence pairs at approximately 20M, 25M, and 30M matrix cells.

## Benchmark Methodology

- 9 sequence pairs
- 7 repetitions per pair
- Median end-to-end execution time
- Randomized CPU/GPU/AUTO execution order per repetition
- Deterministic DNA sequence generation
- Correctness comparison across all implementations

Hardware:
- Intel Core i5-1235U
- Intel Iris Xe Graphics
- OpenCL 3.0 NEO

## Results

### Randomized benchmark run 1

| Query | Reference | Cells | CPU ms | GPU ms | Faster |
|---:|---:|---:|---:|---:|---|
| 4472 | 4472 | 20.0M | 112.460 | 112.666 | CPU |
| 2236 | 8944 | 20.0M | 114.475 | 110.868 | GPU |
| 1000 | 20000 | 20.0M | 115.828 | 148.981 | CPU |
| 5000 | 5000 | 25.0M | 147.063 | 134.392 | GPU |
| 2500 | 10000 | 25.0M | 146.754 | 133.644 | GPU |
| 1000 | 25000 | 25.0M | 155.599 | 185.400 | CPU |
| 5477 | 5477 | 30.0M | 185.547 | 164.829 | GPU |
| 2738 | 10955 | 30.0M | 222.976 | 169.999 | GPU |
| 1000 | 30000 | 30.0M | 218.329 | 243.223 | CPU |

### Randomized benchmark run 2

| Query | Reference | Cells | CPU ms | GPU ms | Faster |
|---:|---:|---:|---:|---:|---|
| 4472 | 4472 | 20.0M | 128.322 | 130.157 | CPU |
| 2236 | 8944 | 20.0M | 121.703 | 117.011 | GPU |
| 1000 | 20000 | 20.0M | 121.483 | 154.305 | CPU |
| 5000 | 5000 | 25.0M | 149.846 | 140.422 | GPU |
| 2500 | 10000 | 25.0M | 172.316 | 143.151 | GPU |
| 1000 | 25000 | 25.0M | 174.566 | 197.805 | CPU |
| 5477 | 5477 | 30.0M | 205.578 | 163.485 | GPU |
| 2738 | 10955 | 30.0M | 205.430 | 162.660 | GPU |
| 1000 | 30000 | 30.0M | 202.652 | 230.641 | CPU |

## Findings

Across both randomized runs:

- GPU won 5 of 9 tested shapes in each run.
- CPU won all three cases where the shorter sequence was 1000 bases.
- GPU consistently performed better for the tested 25M and 30M balanced or moderately asymmetric cases.
- At approximately 20M cells, performance was close for balanced sequences, while the moderately asymmetric case favored GPU.
- Matrix cell count alone does not adequately describe the performance crossover.

All benchmark correctness checks passed.

## Updated Automatic Dispatch Rule

The dispatcher now uses two conditions:

1. Matrix cells must be at least 25,000,000.
2. The shorter sequence must contain at least 2,500 bases.

If both conditions are satisfied, the dispatcher attempts GPU 16x32 alignment.

Otherwise, it uses CPU alignment.

If GPU execution raises RuntimeError, the dispatcher falls back to CPU.

### Current constants

- `GPU_32_MIN_CELLS = 25_000_000`
- `GPU_32_MIN_SHORTER_SEQUENCE = 2_500`

## Testing

The updated dispatcher tests cover:
- CPU selection for small matrices.
- GPU selection when both thresholds are met.
- CPU selection when the shorter sequence is too small.
- Asymmetric sequence handling.
- GPU failure fallback.
- Custom scoring parameters.
- Invalid sequence errors.

Full test suite: **119 passed**.

## Limitations

- Results are specific to the tested Intel Iris Xe system.
- The thresholds are provisional, not universal.
- Only selected sequence shapes and lengths were tested.
- Seven repetitions per case provide useful comparisons but do not establish a universal performance crossover.
- Additional hardware and workload testing is required before treating the thresholds as production defaults.

## Day 16 Conclusion

Day 16 demonstrated that sequence shape affects CPU/GPU performance independently of total matrix size.

A shape-aware dispatcher is therefore more appropriate than a matrix-size-only rule for the tested hardware.
