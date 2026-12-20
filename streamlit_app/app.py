import sys
import time
from pathlib import Path

import streamlit as st

# Allow the app to import GeneWeaver modules from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment import smith_waterman
from src.sequence_validation import validate_dna_sequence


st.set_page_config(
    page_title="GeneWeaver | DNA Alignment Engine",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 GeneWeaver")
st.subheader("GPU-Accelerated CRISPR Alignment Engine")

st.write(
    "Align two DNA sequences using the Smith–Waterman local alignment algorithm."
)

st.info(
    "Public deployment uses the CPU backend. "
    "The GPU implementation remains available in compatible local environments."
)

col1, col2 = st.columns(2)

with col1:
    query_input = st.text_area(
        "Query DNA Sequence",
        value="ACGTACGT",
        height=150,
    )

with col2:
    reference_input = st.text_area(
        "Reference DNA Sequence",
        value="ACGTTCGT",
        height=150,
    )

st.caption(
    "Supported DNA symbols: A, C, G, T and IUPAC ambiguity codes."
)

if st.button("Run DNA Alignment", type="primary"):

    try:
        query = validate_dna_sequence(query_input, "Query sequence")
        reference = validate_dna_sequence(
            reference_input,
            "Reference sequence",
        )

        matrix_cells = (len(query) + 1) * (len(reference) + 1)

        if matrix_cells > 2_000_000:
            st.error(
                "Sequences are too large for the public demo. "
                "Please use shorter sequences."
            )
            st.stop()

        start_time = time.perf_counter()

        result = smith_waterman(query, reference)

        execution_time = time.perf_counter() - start_time

        st.success("Alignment completed successfully!")

        st.subheader("Alignment Results")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric("Alignment Score", result.score)
        metric2.metric("Query Length", len(query))
        metric3.metric("Reference Length", len(reference))

        st.write("**Aligned Query**")
        st.code(result.aligned_query)

        st.write("**Aligned Reference**")
        st.code(result.aligned_reference)

        st.write("**Alignment Positions**")
        st.write(
            f"Query: {result.query_start} – {result.query_end}"
        )
        st.write(
            f"Reference: {result.reference_start} – "
            f"{result.reference_end}"
        )

        st.write(
            f"**Execution Time:** {execution_time * 1000:.3f} ms"
        )

        st.caption("Execution backend: CPU (Numba)")

    except (ValueError, TypeError) as error:
        st.error(str(error))

    except Exception as error:
        st.error(f"Alignment failed: {error}")


st.divider()
st.caption("GeneWeaver | GPU-Accelerated CRISPR Alignment Engine")