
import pytest

from src.alignment import smith_waterman
from src.batch_alignment import batch_align_fasta


def test_batch_alignment_returns_all_sequences(tmp_path):
    fasta_file = tmp_path / "queries.fasta"

    fasta_file.write_text(
        ">query1\nACGT\n"
        ">query2\nAAAA\n"
        ">query3\nACGTACGT\n",
        encoding="utf-8",
    )

    results = batch_align_fasta(
        reference="ACGTACGT",
        fasta_path=str(fasta_file),
    )

    assert len(results) == 3

    sequence_ids = {
        result.sequence_id for result in results
    }

    assert sequence_ids == {
        "query1",
        "query2",
        "query3",
    }


def test_batch_alignment_sorts_by_score(tmp_path):
    fasta_file = tmp_path / "queries.fasta"

    fasta_file.write_text(
        ">weak\nTTTT\n"
        ">strong\nACGTACGT\n"
        ">medium\nACGT\n",
        encoding="utf-8",
    )

    results = batch_align_fasta(
        reference="ACGTACGT",
        fasta_path=str(fasta_file),
    )

    scores = [
        result.alignment.score for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_batch_alignment_matches_single_alignment(tmp_path):
    fasta_file = tmp_path / "queries.fasta"

    fasta_file.write_text(
        ">query1\nACGT\n"
        ">query2\nACGTACGT\n",
        encoding="utf-8",
    )

    results = batch_align_fasta(
        reference="ACGTACGT",
        fasta_path=str(fasta_file),
    )

    result_map = {
        result.sequence_id: result.alignment
        for result in results
    }

    assert result_map["query1"] == smith_waterman(
        "ACGT",
        "ACGTACGT",
    )

    assert result_map["query2"] == smith_waterman(
        "ACGTACGT",
        "ACGTACGT",
    )


def test_batch_alignment_rejects_invalid_reference(tmp_path):
    fasta_file = tmp_path / "queries.fasta"

    fasta_file.write_text(
        ">query1\nACGT\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        batch_align_fasta(
            reference="ACGTX",
            fasta_path=str(fasta_file),
        )


def test_batch_alignment_rejects_missing_fasta_file():
    with pytest.raises(FileNotFoundError):
        batch_align_fasta(
            reference="ACGT",
            fasta_path="missing_queries.fasta",
        )


def test_batch_alignment_preserves_custom_scoring(tmp_path):
    fasta_file = tmp_path / "queries.fasta"

    fasta_file.write_text(
        ">query1\nACGTACGT\n",
        encoding="utf-8",
    )

    results = batch_align_fasta(
        reference="ACGTTCGT",
        fasta_path=str(fasta_file),
        match_score=3,
        mismatch_score=-2,
        gap_penalty=-3,
    )

    expected = smith_waterman(
        "ACGTACGT",
        "ACGTTCGT",
        3,
        -2,
        -3,
    )

    assert results[0].alignment == expected
