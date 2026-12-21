
"""
GeneWeaver - Batch DNA Sequence Alignment

Aligns multiple FASTA query sequences against one reference
using the automatic CPU/GPU Smith-Waterman dispatcher.
"""

from dataclasses import dataclass
from typing import Dict, List

from src.alignment import AlignmentResult
from src.auto_alignment import smith_waterman_auto
from src.fasta_parser import parse_fasta
from src.sequence_validation import validate_dna_sequence


@dataclass
class BatchAlignmentResult:
    """Stores one query's batch alignment result."""

    sequence_id: str
    alignment: AlignmentResult


def batch_align_sequences(
    reference: str,
    sequences: Dict[str, str],
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> List[BatchAlignmentResult]:
    """Align already-parsed query sequences against a reference."""

    reference = validate_dna_sequence(reference, "Reference")

    results = []

    for sequence_id, query in sequences.items():
        alignment = smith_waterman_auto(
            query,
            reference,
            match_score,
            mismatch_score,
            gap_penalty,
        )

        results.append(
            BatchAlignmentResult(
                sequence_id=sequence_id,
                alignment=alignment,
            )
        )

    results.sort(
        key=lambda result: result.alignment.score,
        reverse=True,
    )

    return results


def batch_align_fasta(
    reference: str,
    fasta_path: str,
    match_score: int = 2,
    mismatch_score: int = -1,
    gap_penalty: int = -2,
) -> List[BatchAlignmentResult]:
    """Parse a FASTA file and align every sequence against a reference."""

    sequences = parse_fasta(fasta_path)

    return batch_align_sequences(
        reference=reference,
        sequences=sequences,
        match_score=match_score,
        mismatch_score=mismatch_score,
        gap_penalty=gap_penalty,
    )
