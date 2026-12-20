
# GeneWeaver Architecture

## System Architecture

GeneWeaver accepts DNA sequences and processes them
through FASTA parsing and sequence validation.

The automatic dispatcher selects the CPU or GPU
implementation based on sequence dimensions.

The CPU implementation executes Smith-Waterman alignment.
The GPU implementation uses tiled OpenCL computation
and performs final traceback reconstruction on the CPU.

## Processing Workflow

1. DNA sequence input.
2. FASTA parsing.
3. DNA sequence validation.
4. Automatic CPU/GPU dispatch.
5. Smith-Waterman alignment.
6. Traceback reconstruction.
7. Final alignment output.
