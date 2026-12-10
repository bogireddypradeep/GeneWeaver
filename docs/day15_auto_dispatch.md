

\# Day 15 - Automatic CPU/GPU Dispatcher



\## Objective



Implement an automatic execution layer that selects between the optimized CPU Smith-Waterman implementation and the experimental GPU 16x32 implementation.



The dispatcher aims to use the faster backend based on the alignment matrix size while preserving alignment correctness.



\## Implementation



New file:



\- `src/auto\_alignment.py`



Public function:



```python

smith\_waterman\_auto(

&#x20;   query,

&#x20;   reference,

&#x20;   match\_score=2,

&#x20;   mismatch\_score=-1,

&#x20;   gap\_penalty=-2,

)

```



The dispatcher uses:



\- CPU: `src/alignment.py`

\- GPU: `src/gpu\_alignment\_tiled\_32.py`



The existing CPU and GPU implementations were not modified.



\## Dispatch Strategy



The dispatcher calculates the alignment matrix size:



```python

matrix\_cells = (len(query) + 1) \* (len(reference) + 1)

```



Current threshold:



```python

GPU\_32\_MIN\_CELLS = 12\_257\_001

```



Selection rules:



\- Below the threshold: use CPU.

\- At or above the threshold: attempt GPU 16x32.

\- If GPU execution raises `RuntimeError`: fall back to CPU.



The threshold corresponds to an approximately 3500 x 3500 alignment matrix.



It is based on benchmark observations from the Intel Iris Xe development system and is provisional.



\## Correctness and Tests



New test file:



\- `tests/test\_auto\_alignment.py`



Six dispatcher tests were added:



1\. CPU selection for small matrices.

2\. GPU selection at the threshold.

3\. Matrix-size-based selection for asymmetric sequences.

4\. CPU fallback when GPU execution fails.

5\. Preservation of custom scoring parameters.

6\. Invalid sequence errors are not hidden.



Full test suite:



```text

118 passed

```



The tests were executed using:



```cmd

python -m pytest -v

```



\## Automatic Dispatcher Benchmark



New benchmark file:



\- `benchmarks/benchmark\_auto\_alignment.py`



Benchmark configuration:



\- Sequence lengths: 3000, 3250, 3500, 3750, 4000

\- Repetitions: 5

\- Timing: Median end-to-end execution time

\- Deterministic random DNA sequences

\- Identical alignment results checked across all three implementations



\### Results



| Length | CPU (ms) | GPU 16x32 (ms) | Auto (ms) | Selected backend |

|---:|---:|---:|---:|---|

| 3000 | 100.794 | 99.282 | 99.813 | CPU |

| 3250 | 114.165 | 106.276 | 120.168 | CPU |

| 3500 | 135.672 | 125.127 | 123.881 | GPU 16x32 |

| 3750 | 168.487 | 134.199 | 139.299 | GPU 16x32 |

| 4000 | 178.425 | 146.192 | 137.770 | GPU 16x32 |



Correctness: All five sequence lengths produced identical `AlignmentResult` objects across CPU, GPU, and automatic execution.



\### Benchmark Observations



\- The dispatcher selected the intended backend at every tested length.

\- GPU 16x32 was faster than CPU in this benchmark run at all five lengths.

\- Automatic execution was close to the selected backend's execution time.

\- Some timing variation occurred between direct and automatic execution.



Earlier Day 14 measurements showed a different crossover pattern. This indicates that performance can vary with system load, thermal conditions, and benchmark conditions.



The current 3500-base threshold should therefore be treated as a provisional heuristic, not a universal CPU/GPU crossover point.



\## Limitations



\- The threshold is based primarily on equal-length sequence benchmarks.

\- Asymmetric sequence workloads need further benchmarking.

\- Results come from one Intel Iris Xe integrated GPU system.

\- The GPU 16x32 implementation remains experimental.

\- Runtime fallback currently handles `RuntimeError`; other unexpected exception types are not silently suppressed.

\- Automatic dispatch does not guarantee the fastest backend for every workload.



\## Day 15 Outcome



Implemented and tested an automatic CPU/GPU dispatch layer.



The dispatcher provides:



\- Matrix-size-based backend selection.

\- CPU fallback when GPU execution raises `RuntimeError`.

\- Support for custom scoring parameters.

\- Consistent `AlignmentResult` output.

\- Six additional automated tests.

\- A benchmark comparing direct CPU, direct GPU, and automatic execution.



The implementation is ready for further validation and performance tuning.



