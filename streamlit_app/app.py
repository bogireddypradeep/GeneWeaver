
import sys
import time
import tempfile
from pathlib import Path

import streamlit as st

# Allow imports from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment import smith_waterman
from src.batch_alignment import batch_align_sequences
from src.fasta_parser import parse_fasta
from src.sequence_validation import validate_dna_sequence
from src.alignment_visualization import classify_alignment_columns


st.set_page_config(
    page_title="GeneWeaver | DNA Alignment Engine",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 GeneWeaver")
st.subheader("GPU-Accelerated CRISPR Alignment Engine")

st.write(
    "Align DNA sequences using the Smith-Waterman "
    "local alignment algorithm."
)

st.info(
    "Public deployment uses the CPU backend. "
    "The GPU implementation remains available in compatible local environments."
)

MAX_MATRIX_CELLS = 2_000_000


def display_alignment_visualization(aligned_query, aligned_reference):
    """Display DNA alignment with colored matches, mismatches and gaps."""

    columns = classify_alignment_columns(
        aligned_query,
        aligned_reference,
    )

    colors = {
        "match": "#16a34a",
        "mismatch": "#dc2626",
        "gap": "#d97706",
    }

    query_html = ""
    reference_html = ""
    marker_html = ""

    for column in columns:
        color = colors[column["status"]]

        query_html += (
            f'<span style="color:{color};font-weight:bold;">'
            f'{column["query"]}</span>'
        )

        reference_html += (
            f'<span style="color:{color};font-weight:bold;">'
            f'{column["reference"]}</span>'
        )

        marker = (
            "|"
            if column["status"] == "match"
            else " "
        )

        marker_html += (
            f'<span style="color:{color};">{marker}</span>'
        )

    st.markdown("**Color-coded DNA Alignment**")

    st.markdown(
        f"""
        <div style="
            font-family: monospace;
            font-size: 15px;
            line-height: 1.8;
            overflow-x: auto;
            white-space: pre;
        ">
        Reference: {reference_html}<br>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
        {marker_html}<br>
        Query:&nbsp;&nbsp;&nbsp; {query_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
    """
    <div style="font-size: 14px;">
        <span style="color: #16a34a;">● Green = Match</span>
        &nbsp; | &nbsp;
        <span style="color: #dc2626;">● Red = Mismatch</span>
        &nbsp; | &nbsp;
        <span style="color: #d97706;">● Orange = Gap</span>
    </div>
    """,
    unsafe_allow_html=True,
)

mode = st.radio(
    "Select Alignment Mode",
    ["Single Alignment", "Batch FASTA Alignment"],
    horizontal=True,
)


if mode == "Single Alignment":

    st.subheader("Single DNA Alignment")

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
        "Supported symbols: A, C, G, T and IUPAC ambiguity codes."
    )

    if st.button("Run DNA Alignment", type="primary"):

        try:
            query = validate_dna_sequence(
                query_input,
                "Query sequence",
            )

            reference = validate_dna_sequence(
                reference_input,
                "Reference sequence",
            )

            matrix_cells = (
                (len(query) + 1) * (len(reference) + 1)
            )

            if matrix_cells > MAX_MATRIX_CELLS:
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

            display_alignment_visualization(
            result.aligned_query,
            result.aligned_reference,)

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
                f"**Execution Time:** "
                f"{execution_time * 1000:.3f} ms"
            )

            st.caption("Execution backend: CPU (Numba)")

        except (ValueError, TypeError) as error:
            st.error(str(error))

        except Exception as error:
            st.error(f"Alignment failed: {error}")


elif mode == "Batch FASTA Alignment":

    st.subheader("Batch FASTA Alignment")

    st.write(
        "Upload a FASTA file containing multiple DNA sequences. "
        "Choose one sequence as the reference for alignment."
    )

    uploaded_file = st.file_uploader(
        "Upload FASTA file",
        type=["fasta", "fa", "fna"],
    )

    if uploaded_file is not None:

        fasta_path = None

        try:
            fasta_content = uploaded_file.getvalue().decode("utf-8")

            # Create a temporary FASTA file for parsing.
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".fasta",
                delete=False,
            ) as fasta_file:
                fasta_file.write(fasta_content)
                fasta_path = Path(fasta_file.name)

            # Parse the FASTA file only once.
            sequences = parse_fasta(str(fasta_path))

            st.success(
                f"Successfully loaded {len(sequences)} FASTA sequences."
            )

        except (ValueError, TypeError, UnicodeDecodeError) as error:
            st.error(str(error))
            sequences = None

        except Exception as error:
            st.error(f"FASTA processing failed: {error}")
            sequences = None

        finally:
            # Remove the temporary file even if parsing fails.
            if fasta_path is not None:
                fasta_path.unlink(missing_ok=True)

        if sequences:

            sequence_ids = list(sequences.keys())

            reference_id = st.selectbox(
                "Select Reference Sequence",
                sequence_ids,
            )

            reference = sequences[reference_id]

            st.write(f"**Reference ID:** {reference_id}")
            st.write(f"**Reference Length:** {len(reference)} bases")

            if st.button("Run Batch Alignment", type="primary"):

                query_sequences = {
                    sequence_id: sequence
                    for sequence_id, sequence in sequences.items()
                    if sequence_id != reference_id
                }

                if not query_sequences:
                    st.warning(
                        "The FASTA file must contain at least "
                        "two sequences for batch alignment."
                    )
                    st.stop()

                oversized = [
                    sequence_id
                    for sequence_id, sequence in query_sequences.items()
                    if (
                        (len(sequence) + 1)
                        * (len(reference) + 1)
                        > MAX_MATRIX_CELLS
                    )
                ]

                if oversized:
                    st.error(
                        "Some alignments exceed the public demo "
                        "size limit: "
                        + ", ".join(oversized)
                    )
                    st.stop()

                try:
                    start_time = time.perf_counter()

                    results = batch_align_sequences(
                        reference=reference,
                        sequences=query_sequences,
                    )

                    execution_time = time.perf_counter() - start_time

                    st.success(
                        "Batch alignment completed successfully!"
                    )

                    st.subheader("Batch Alignment Results")

                    metric1, metric2, metric3 = st.columns(3)

                    metric1.metric("Sequences Aligned", len(results))
                    metric2.metric(
                        "Best Alignment Score",
                        results[0].alignment.score,
                    )
                    metric3.metric(
                        "Execution Time",
                        f"{execution_time * 1000:.3f} ms",
                    )

                    for rank, item in enumerate(results, start=1):

                        with st.expander(
                            f"#{rank} {item.sequence_id} "
                            f"— Score: {item.alignment.score}"
                        ):

                            st.write("**Aligned Query**")
                            st.code(item.alignment.aligned_query)

                            st.write("**Aligned Reference**")
                            st.code(item.alignment.aligned_reference)

                            display_alignment_visualization(
                                item.alignment.aligned_query,
                                item.alignment.aligned_reference,
                            )

                            st.write(
                                f"Query positions: "
                                f"{item.alignment.query_start} – "
                                f"{item.alignment.query_end}"
                            )

                            st.write(
                                f"Reference positions: "
                                f"{item.alignment.reference_start} – "
                                f"{item.alignment.reference_end}"
                            )

                    st.caption("Execution backend: CPU (Numba)")

                except Exception as error:
                    st.error(f"Batch alignment failed: {error}")


st.divider()
st.caption("GeneWeaver | GPU-Accelerated CRISPR Alignment Engine")
