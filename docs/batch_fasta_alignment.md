
# Batch FASTA Alignment

## Overview

GeneWeaver supports batch DNA sequence alignment using FASTA files.

The feature allows users to upload a FASTA file containing multiple DNA sequences, select a reference sequence, and align all remaining sequences against that reference.

The alignment process uses the Smith-Waterman local alignment algorithm through GeneWeaver's automatic CPU/GPU alignment dispatcher.

## Features

- Upload FASTA files.
- Parse multiple DNA sequences.
- Select a reference sequence.
- Align multiple query sequences against the reference.
- Rank results by alignment score in descending order.
- Display aligned query and reference sequences.
- Display alignment coordinates.
- Measure batch execution time.
- Support IUPAC DNA ambiguity codes.
- Validate DNA sequences before alignment.

## Implementation

### Main module

`src/batch_alignment.py`

The module provides:

`batch_align_fasta()`

Parameters:

- `reference`: Reference DNA sequence.
- `fasta_path`: Path to the input FASTA file.
- `match_score`: Match scoring value.
- `mismatch_score`: Mismatch scoring value.
- `gap_penalty`: Gap penalty value.

The function parses the FASTA file, validates the reference sequence, aligns every query sequence against the reference, and sorts the results by alignment score.

### Streamlit interface

`streamlit_app/app.py`

The public application provides two modes:

1. Single Alignment
2. Batch FASTA Alignment

In batch mode, users upload a FASTA file and select a reference sequence. The remaining sequences are aligned and displayed in descending score order.

## Execution and Results

Test FASTA dataset:

- Reference_1
- Query_1
- Query_2
- Query_3

Reference sequence length: 12 bases.

Observed results:

| Rank | Sequence | Alignment Score |
|---|---|---:|
| 1 | Query_1 | 16 |
| 2 | Query_2 | 13 |
| 3 | Query_3 | 10 |

Execution time: 2.304 ms.

Execution backend: CPU (Numba).

## Validation

The batch alignment module has six dedicated unit tests covering:

- Returning all query sequences.
- Sorting results by alignment score.
- Matching individual Smith-Waterman results.
- Rejecting invalid reference sequences.
- Handling missing FASTA files.
- Preserving custom scoring parameters.

Full project test suite:

- Total tests: 136
- Passed: 136
- Failed: 0
- Execution time: 1.83 seconds

## Resource Protection

The public Streamlit application limits each alignment matrix to 2,000,000 cells to help control CPU and memory usage.

## Conclusion

Batch FASTA alignment extends GeneWeaver from individual sequence comparison to multi-sequence alignment.

This feature improves the usability of the engine for comparing multiple DNA query sequences against a common reference.
