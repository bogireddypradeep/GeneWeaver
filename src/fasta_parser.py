
"""
GeneWeaver - FASTA Parser

Reads and validates DNA sequences from FASTA files using Biopython.
Supports all 15 standard IUPAC DNA nucleotide symbols.
Includes strict FASTA structure validation.
"""

from pathlib import Path
from typing import Dict

from Bio import SeqIO

from src.sequence_validation import validate_dna_sequence


def _validate_fasta_structure(path: Path) -> None:
    """
    Validate FASTA headers and record structure before parsing.

    Raises:
        ValueError: If headers are empty or sequence data appears
                    before the first FASTA header.
    """

    found_header = False

    with path.open("r", encoding="utf-8") as fasta_file:
        for line_number, line in enumerate(fasta_file, start=1):
            stripped_line = line.strip()

            # Ignore blank lines.
            if not stripped_line:
                continue

            # Validate FASTA headers.
            if stripped_line.startswith(">"):
                header = stripped_line[1:].strip()

                if not header:
                    raise ValueError(
                        f"Empty FASTA header at line {line_number}."
                    )

                found_header = True

            # Sequence data must follow a FASTA header.
            elif not found_header:
                raise ValueError(
                    f"Sequence data found before FASTA header "
                    f"at line {line_number}."
                )


def parse_fasta(file_path: str) -> Dict[str, str]:
    """
    Parse a FASTA file and return validated DNA sequences.

    Args:
        file_path: Path to the FASTA file.

    Returns:
        Dictionary mapping sequence identifiers to DNA sequences.

    Raises:
        FileNotFoundError: If the FASTA file does not exist.
        ValueError: If the file contains malformed records,
                    invalid DNA symbols, duplicate identifiers,
                    empty sequences, or no records.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"FASTA file not found: {file_path}"
        )

    _validate_fasta_structure(path)

    sequences = {}

    try:
        for record in SeqIO.parse(str(path), "fasta"):
            sequence_id = record.id

            if not sequence_id:
                raise ValueError(
                    "FASTA record contains an empty sequence identifier."
                )

            if sequence_id in sequences:
                raise ValueError(
                    f"Duplicate sequence identifier: {sequence_id}"
                )

            sequence = validate_dna_sequence(
                str(record.seq),
                f"Sequence '{sequence_id}'"
            )

            sequences[sequence_id] = sequence

    except (ValueError, TypeError):
        raise

    except Exception as exc:
        raise ValueError(
            f"Unable to parse FASTA file: {exc}"
        ) from exc

    if not sequences:
        raise ValueError(
            "No sequences found in FASTA file."
        )

    return sequences
