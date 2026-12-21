
"""
GeneWeaver - DNA Alignment Visualization

Classifies aligned DNA bases as matches, mismatches,
or gaps for visual presentation.
"""


def classify_alignment_columns(aligned_query, aligned_reference):
    """
    Classify each column of a Smith-Waterman alignment.

    Returns a list of dictionaries containing:
    query base, reference base, and alignment status.
    """

    if len(aligned_query) != len(aligned_reference):
        raise ValueError(
            "Aligned query and reference must have equal lengths."
        )

    columns = []

    for query_base, reference_base in zip(
        aligned_query,
        aligned_reference,
    ):

        if query_base == "-" or reference_base == "-":
            status = "gap"

        elif query_base == reference_base:
            status = "match"

        else:
            status = "mismatch"

        columns.append(
            {
                "query": query_base,
                "reference": reference_base,
                "status": status,
            }
        )

    return columns
