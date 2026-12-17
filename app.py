
import streamlit as st
import pandas as pd

from dotenv import load_dotenv

from ragtrust.config import KB_DIR, EVAL_FILE, REPORT_DIR
from ragtrust.ingest import load_documents, chunk_documents
from ragtrust.retrieval import VectorRetriever
from ragtrust.generation import generate_answer
from ragtrust.evaluation import (
    load_questions,
    retrieval_experiment,
    answer_evaluation
)


load_dotenv()

st.set_page_config(
    page_title="RAGTrust",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 RAGTrust")

st.caption(
    "Intelligent RAG Evaluation, Configuration Comparison "
    "and Failure Analysis"
)


# --------------------------------------------------
# LOAD KNOWLEDGE BASE
# --------------------------------------------------

documents = load_documents(KB_DIR)

if not documents:
    st.warning(
        f"No PDF/TXT documents found in {KB_DIR}. "
        "Add documents to data/knowledge_base."
    )
    st.stop()


# --------------------------------------------------
# REPORT PATHS
# --------------------------------------------------

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

retrieval_summary_path = (
    REPORT_DIR / "retrieval_summary.csv"
)

retrieval_details_path = (
    REPORT_DIR / "retrieval_details.csv"
)

answer_report_path = (
    REPORT_DIR / "answer_faithfulness.csv"
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Knowledge base")

st.sidebar.metric(
    "Loaded document sections",
    len(documents)
)

chunk_size = st.sidebar.selectbox(
    "Chunk size (words)",
    [300, 500, 800],
    index=1
)

overlap = st.sidebar.slider(
    "Chunk overlap (words)",
    20,
    160,
    80,
    step=20
)

top_k = st.sidebar.slider(
    "Top-K retrieved chunks",
    1,
    10,
    5
)

st.sidebar.divider()

st.sidebar.subheader("Evaluation settings")

batch_size = st.sidebar.selectbox(
    "Questions per evaluation",
    [1, 3, 5],
    index=1
)

st.sidebar.caption(
    "Each successfully evaluated question can require "
    "two Gemini API requests."
)


# --------------------------------------------------
# LOAD EVALUATION PROGRESS
# --------------------------------------------------

questions = load_questions(EVAL_FILE)

total_questions = len(questions)

if answer_report_path.exists():
    saved_results = pd.read_csv(answer_report_path)
else:
    saved_results = pd.DataFrame()


if (
    not saved_results.empty
    and "evaluation_status" in saved_results.columns
):
    completed_ids = set(
        saved_results.loc[
            saved_results["evaluation_status"] == "completed",
            "question_id"
        ].astype(str)
    )
else:
    completed_ids = set()


remaining_count = max(
    0,
    total_questions - len(completed_ids)
)


# --------------------------------------------------
# TABS
# --------------------------------------------------

tab_chat, tab_exp, tab_eval, tab_about = st.tabs(
    [
        "Ask documents",
        "Retrieval experiments",
        "Answer evaluation",
        "Methodology"
    ]
)


# ==================================================
# TAB 1: ASK DOCUMENTS
# ==================================================

with tab_chat:

    st.subheader("Ask your knowledge base")

    question = st.text_input(
        "Enter a question"
    )

    if st.button(
        "Retrieve and answer",
        type="primary",
        disabled=not question.strip()
    ):

        chunks = chunk_documents(
            documents,
            chunk_size=chunk_size,
            overlap=overlap
        )

        retriever = VectorRetriever().fit(chunks)

        retrieved = retriever.search(
            question,
            top_k=top_k
        )

        st.markdown("### Retrieved evidence")

        for i, item in enumerate(retrieved, 1):

            label = (
                f"{i}. {item['source']} | "
                f"similarity {item['similarity']:.3f}"
            )

            if item.get("page"):
                label += f" | page {item['page']}"

            with st.expander(label):
                st.write(item["text"])

        try:

            answer = generate_answer(
                question,
                retrieved
            )

            st.markdown("### Answer")
            st.write(answer)

        except Exception as exc:

            st.error(str(exc))


# ==================================================
# TAB 2: RETRIEVAL EXPERIMENTS
# ==================================================

with tab_exp:

    st.subheader("Compare retrieval configurations")

    st.write(
        "Compare chunk sizes against expected source labels "
        "in the evaluation dataset."
    )

    if st.button("Run retrieval comparison"):

        with st.spinner(
            "Embedding documents and running experiments..."
        ):

            summary, details = retrieval_experiment(
                documents,
                questions,
                chunk_sizes=(300, 500, 800),
                top_k=top_k
            )

        st.markdown("#### Configuration summary")

        st.dataframe(
            summary,
            use_container_width=True
        )

        st.markdown("#### Retrieval hit rate")

        st.bar_chart(
            summary.set_index("chunk_size")[
                "retrieval_hit_rate"
            ]
        )

        st.markdown("#### Per-question results")

        st.dataframe(
            details,
            use_container_width=True
        )

        summary.to_csv(
            retrieval_summary_path,
            index=False
        )

        details.to_csv(
            retrieval_details_path,
            index=False
        )

        st.download_button(
            "Download retrieval results",
            details.to_csv(index=False),
            file_name="retrieval_details.csv",
            mime="text/csv"
        )

        st.success(
            "Retrieval reports saved in reports/generated/"
        )


# ==================================================
# TAB 3: ANSWER EVALUATION
# ==================================================

with tab_eval:

    st.subheader("Evaluate answer faithfulness")

    st.warning(
        "LLM-as-judge scores are automated estimates, "
        "not independent proof of factual correctness."
    )

    # Progress information
    st.markdown("### Evaluation progress")

    progress = (
        len(completed_ids) / total_questions
        if total_questions else 0
    )

    st.progress(progress)

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Total questions",
        total_questions
    )

    p2.metric(
        "Completed",
        len(completed_ids)
    )

    p3.metric(
        "Remaining",
        remaining_count
    )

    st.info(
        f"Current batch size: {batch_size} questions. "
        "Each completed question can use two Gemini requests."
    )

    # Run evaluation
    if st.button(
        "Run answer evaluation",
        disabled=(remaining_count == 0)
    ):

        with st.spinner(
            f"Evaluating up to {batch_size} new questions..."
        ):

            try:

                results = answer_evaluation(
                    documents,
                    questions,
                    chunk_size=chunk_size,
                    top_k=top_k,
                    max_questions=batch_size
                )

                # Save cumulative results.
                results.to_csv(
                    answer_report_path,
                    index=False
                )

                st.success(
                    "Evaluation batch processed successfully."
                )

                # Show cumulative results.
                st.markdown("### Evaluation results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                if "evaluation_status" in results.columns:

                    completed = results[
                        results["evaluation_status"] == "completed"
                    ]

                    failed = results[
                        results["evaluation_status"].isin(
                            ["error", "quota_exceeded"]
                        )
                    ]

                    quota_errors = results[
                        results["evaluation_status"] == "quota_exceeded"
                    ]

                else:

                    completed = pd.DataFrame()
                    failed = pd.DataFrame()
                    quota_errors = pd.DataFrame()

                valid_scores = (
                    pd.to_numeric(
                        completed["faithfulness_score_0_5"],
                        errors="coerce"
                    ).dropna()
                    if not completed.empty
                    else pd.Series(dtype=float)
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Completed evaluations",
                    len(completed)
                )

                c2.metric(
                    "Mean faithfulness score",
                    (
                        f"{valid_scores.mean():.2f}/5"
                        if not valid_scores.empty
                        else "N/A"
                    )
                )

                c3.metric(
                    "Failed evaluations",
                    len(failed)
                )

                if not quota_errors.empty:

                    st.error(
                        "Gemini API quota exhausted. "
                        "Completed results have been preserved. "
                        "Wait for quota reset before continuing."
                    )

                elif len(completed_ids) + len(
                    results
                ) >= total_questions:

                    st.success(
                        "Check the progress indicator for "
                        "the final evaluation status."
                    )

                st.download_button(
                    "Download complete answer evaluation CSV",
                    results.to_csv(index=False),
                    file_name="answer_faithfulness.csv",
                    mime="text/csv"
                )

                st.caption(
                    f"Report saved at: {answer_report_path}"
                )

                st.info(
                    "Refresh the page to update the evaluation "
                    "progress indicator."
                )

            except Exception as exc:

                st.error(
                    f"Evaluation could not be completed: {exc}"
                )

    # Display previously saved results.
    if not saved_results.empty:

        st.divider()

        st.markdown("### Previously saved evaluation results")

        st.dataframe(
            saved_results,
            use_container_width=True
        )

        st.download_button(
            "Download saved evaluation report",
            saved_results.to_csv(index=False),
            file_name="answer_faithfulness.csv",
            mime="text/csv",
            key="download_saved_evaluation"
        )

    if remaining_count == 0:

        st.success(
            "All questions in the evaluation dataset "
            "have completed evaluations."
        )


# ==================================================
# TAB 4: METHODOLOGY
# ==================================================

with tab_about:

    st.subheader("How RAGTrust works")

    st.markdown("""
    ### 1. Document ingestion
    Reads PDF and TXT files from the knowledge base.

    ### 2. Text chunking
    Splits documents into overlapping word windows.

    ### 3. Embeddings
    Sentence Transformers converts document chunks into vectors.

    ### 4. Vector retrieval
    FAISS performs similarity search using normalized vectors.

    ### 5. Answer generation
    Gemini generates answers using retrieved context.

    ### 6. Retrieval evaluation
    Expected source labels measure retrieval hit rate across
    different chunk configurations.

    ### 7. Faithfulness evaluation
    An LLM judge estimates whether generated answers are
    supported by retrieved evidence.

    ### 8. Failure analysis
    Evaluation results can be inspected to identify retrieval
    misses, unsupported claims, and configuration weaknesses.

    ---

    ### Limitations

    - Source labels may be incomplete.
    - Embedding similarity is not proof of relevance.
    - LLM judges can be inconsistent.
    - PDF extraction may lose tables and layout.
    - API quotas can restrict evaluation throughput.
    - A high faithfulness score does not independently
      establish factual correctness.
    """)
