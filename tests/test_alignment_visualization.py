
import pytest

from src.alignment_visualization import classify_alignment_columns


def test_classifies_matching_bases():
    result = classify_alignment_columns("ACGT", "ACGT")

    assert all(column["status"] == "match" for column in result)


def test_classifies_mismatched_bases():
    result = classify_alignment_columns("ACGT", "ATGT")

    assert result[1]["status"] == "mismatch"


def test_classifies_gaps():
    result = classify_alignment_columns("AC-GT", "ACTGT")

    assert result[2]["status"] == "gap"


def test_returns_correct_bases():
    result = classify_alignment_columns("ACGT", "ATGT")

    assert result[1]["query"] == "C"
    assert result[1]["reference"] == "T"


def test_rejects_different_alignment_lengths():
    with pytest.raises(ValueError):
        classify_alignment_columns("ACGT", "ACG")


def test_handles_empty_alignments():
    assert classify_alignment_columns("", "") == []
