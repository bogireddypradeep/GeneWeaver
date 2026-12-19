# GeneWeaver – Final Project Evaluation Report

## 1. Project Overview

**Project Title:** GeneWeaver: GPU-Accelerated CRISPR Alignment Engine

**Technology Stack:** Python, NumPy, Numba, PyOpenCL, OpenCL and Biopython.

GeneWeaver is a DNA sequence alignment engine developed using CPU and GPU computing techniques. It implements the Smith–Waterman local alignment algorithm and provides an automatic mechanism for selecting CPU or GPU execution based on input sequence dimensions.

## 2. Project Objectives

- Implement the Smith–Waterman local alignment algorithm.
- Support standard and ambiguous IUPAC DNA symbols.
- Develop GPU-accelerated alignment using OpenCL.
- Optimize GPU execution through tiled computation.
- Reduce GPU overhead using buffer reuse.
- Implement automatic CPU/GPU dispatch.
- Evaluate correctness, performance and reliability.

## 3. Technical Implementation

The project contains the following major components:

- CPU Smith–Waterman alignment.
- FASTA sequence parsing.
- DNA sequence validation.
- Initial OpenCL GPU implementation.
- 16×16 tiled GPU implementation.
- 16×32 tiled GPU implementation.
- GPU memory optimization.
- Two-stage maximum-score reduction.
- Automatic CPU/GPU dispatcher.

## 4. Development Summary

The project was developed over 20 planned development days.

The development progressed from CPU alignment and FASTA parsing to IUPAC support, Numba optimization, OpenCL GPU implementation, tiled kernels, memory optimization, benchmarking and automatic CPU/GPU dispatch.

The final development phase focused on dispatcher validation, shape sensitivity, timing stability and GPU robustness.

## 5. Testing and Correctness Evaluation

The complete automated test suite was executed successfully.

**Final test result:**
- Total tests: 130
- Passed: 130
- Failed: 0
- Execution time: 3.93 seconds

Testing covered sequence validation, FASTA parsing, alignment scoring, CPU/GPU consistency, tiled GPU implementations, custom scoring and dispatcher behaviour.

## 6. Performance Evaluation

Benchmarking was conducted using an Intel Core i5-1235U processor and Intel Iris Xe integrated GPU.

The evaluation showed that:

- CPU execution is effective for smaller workloads.
- GPU execution can provide better performance for selected larger workloads.
- The 16×32 tiled implementation performed better than the 16×16 implementation in the evaluated large-sequence benchmarks.
- The automatic dispatcher uses matrix size and the shorter sequence length to select an execution backend.

The dispatcher thresholds were retained after the validation conducted during the final development days.

## 7. Project Limitations

1. Dispatcher thresholds are hardware-dependent.
2. Full score and traceback matrices require O(mn) memory.
3. Final traceback reconstruction is performed on the CPU.
4. Concurrent GPU execution has not been validated.
5. The project is an alignment engine, not a complete CRISPR guide-design or off-target prediction platform.

## 8. Future Enhancements

- Validate performance on different GPU architectures.
- Improve memory efficiency for longer DNA sequences.
- Explore GPU-based traceback reconstruction.
- Investigate concurrent execution support.
- Extend the engine towards CRISPR guide evaluation and off-target analysis.
- Improve portability across operating systems and OpenCL devices.

## 9. Conclusion

GeneWeaver successfully implements a CPU and GPU-accelerated DNA local alignment engine using the Smith–Waterman algorithm.

The project combines algorithm implementation, GPU parallelization, memory optimization, benchmarking and automatic CPU/GPU dispatch.

The final automated test suite completed with 130 passing tests. The project demonstrates the practical application of heterogeneous computing to DNA sequence alignment and provides a foundation for further optimization and CRISPR-related research.

**Project Status:** 20-day development completed; final evaluation documented.