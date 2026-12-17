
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
    page_title="RAGTrust | RAG Evaluation",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROFESSIONAL DASHBOARD STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    .main-header {
        font-size: 2.6rem;
        line-height: 1.4;
        font-weight: 800;
        letter-spacing: -1.2px;
        margin-top: 0.3rem;
        margin-bottom: 0.2rem;
        padding-top: 0.2rem;
    }

    .sub-header {
        color: #9299A5;
        font-size: 1rem;
        margin-top: 5px;
        margin-bottom: 22px;
    }

    .section-heading {
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        font-weight: 600;
    }

    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        min-height: 42px;
    }

    div[data-testid="stTabs"] button {
        font-weight: 600;
    }

    .status-text {
        color: #9299A5;
        font-size: 0.9rem;
    }

    hr {
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
    }
</style>

<div class="main-header">🧪 RAGTrust</div>
<div class="sub-header">
    Intelligent RAG Evaluation · Configuration Comparison · Failure Analysis
</div>
""", unsafe_allow_html=True)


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

REPORT_DIR.mkdir(parents=True, exist_ok=True)

retrieval_summary_path = REPORT_DIR / "retrieval_summary.csv"
retrieval_details_path = REPORT_DIR / "retrieval_details.csv"
answer_report_path = REPORT_DIR / "answer_faithfulness.csv"


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("## 🧪 RAGTrust")
st.sidebar.caption("Configuration panel")
st.sidebar.divider()

st.sidebar.subheader("📚 Knowledge base")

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

st.sidebar.subheader("⚙️ Evaluation settings")

batch_size = st.sidebar.selectbox(
    "Questions per evaluation",
    [1, 3, 5],
    index=1
)

st.sidebar.caption(
    "Each successfully evaluated question can require "
    "two Gemini API requests."
)

st.sidebar.divider()

st.sidebar.caption("RAGTrust | RAG Evaluation Platform")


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
    and "question_id" in saved_results.columns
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

completed_count = len(completed_ids)

progress = (
    completed_count / total_questions
    if total_questions else 0
)


# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

st.markdown("### 📊 Project Overview")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Knowledge Base Sections",
    len(documents)
)

m2.metric(
    "Total Test Questions",
    total_questions
)

m3.metric(
    "Completed Evaluations",
    completed_count
)

m4.metric(
    "Remaining Questions",
    remaining_count
)

st.progress(
    progress,
    text=f"Evaluation completion: {progress * 100:.1f}%"
)

st.divider()


# --------------------------------------------------
# TABS
# --------------------------------------------------

tab_chat, tab_exp, tab_eval, tab_about = st.tabs(
    [
        "💬 Ask Documents",
        "🔍 Retrieval Experiments",
        "📈 Answer Evaluation",
        "📘 Methodology"
    ]
)


# ==================================================
# TAB 1: ASK DOCUMENTS
# ==================================================

with tab_chat:

    st.markdown("### Ask Your Knowledge Base")

    st.caption(
        "Retrieve relevant evidence and generate an answer "
        "using your uploaded knowledge-base documents."
    )

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What is the main purpose of this document?"
    )

    if st.button(
        "🔎 Retrieve and Answer",
        type="primary",
        disabled=not question.strip()
    ):

        with st.spinner("Retrieving relevant document sections..."):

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

        st.markdown("#### 📑 Retrieved Evidence")

        if not retrieved:
            st.warning("No relevant evidence was retrieved.")

        for i, item in enumerate(retrieved, 1):

            label = (
                f"{i}. {item['source']} | "
                f"Similarity: {item['similarity']:.3f}"
            )

            if item.get("page"):
                label += f" | Page {item['page']}"

            with st.expander(label):
                st.write(item["text"])

        try:

            with st.spinner("Generating answer with Gemini..."):

                answer = generate_answer(
                    question,
                    retrieved
                )

            st.markdown("#### 🤖 Generated Answer")

            st.success(answer)

        except Exception as exc:

            st.error(f"Answer generation failed: {exc}")


# ==================================================
# TAB 2: RETRIEVAL EXPERIMENTS
# ==================================================

with tab_exp:

    st.markdown("### Retrieval Configuration Comparison")

    st.caption(
        "Compare retrieval performance across different "
        "chunk sizes using expected source labels."
    )

    if st.button(
        "🚀 Run Retrieval Comparison",
        type="primary"
    ):

        with st.spinner(
            "Embedding documents and running experiments..."
        ):

            summary, details = retrieval_experiment(
                documents,
                questions,
                chunk_sizes=(300, 500, 800),
                top_k=top_k
            )

        st.markdown("#### Configuration Summary")

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        if not summary.empty:

            st.markdown("#### Retrieval Hit Rate")

            chart_data = summary.set_index("chunk_size")[
                "retrieval_hit_rate"
            ]

            st.bar_chart(chart_data)

        st.markdown("#### Per-Question Retrieval Results")

        st.dataframe(
            details,
            use_container_width=True,
            hide_index=True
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
            "⬇️ Download Retrieval Results",
            details.to_csv(index=False),
            file_name="retrieval_details.csv",
            mime="text/csv"
        )

        st.success(
            "Retrieval reports saved successfully."
        )



# ==================================================
# SAVED RETRIEVAL ANALYTICS
# ==================================================

    if retrieval_summary_path.exists():

        st.divider()
        st.markdown("#### Saved Retrieval Analytics")

        saved_retrieval = pd.read_csv(retrieval_summary_path)

        if not saved_retrieval.empty:

            st.dataframe(
                saved_retrieval,
                use_container_width=True,
                hide_index=True
            )

            if (
                "chunk_size" in saved_retrieval.columns
                and "retrieval_hit_rate" in saved_retrieval.columns
            ):

                chart_data = saved_retrieval.set_index("chunk_size")[
                    "retrieval_hit_rate"
                ]

                st.markdown("##### Chunk Size Performance")
                st.bar_chart(chart_data)

                best_row = saved_retrieval.loc[
                    saved_retrieval["retrieval_hit_rate"].idxmax()
                ]

                r1, r2 = st.columns(2)

                r1.metric(
                    "Best Hit Rate",
                    f"{best_row['retrieval_hit_rate']:.1%}"
                )

                r2.metric(
                    "Best Chunk Size",
                    str(best_row["chunk_size"])
                )


# ==================================================
# TAB 3: ANSWER EVALUATION
# ==================================================

with tab_eval:

    st.markdown("### Answer Faithfulness Evaluation")

    st.warning(
        "LLM-as-judge scores are automated estimates, "
        "not independent proof of factual correctness."
    )

    st.markdown("#### Evaluation Progress")

    st.progress(
        progress,
        text=f"{completed_count} of {total_questions} questions completed"
    )

    p1, p2, p3 = st.columns(3)

    p1.metric("Total Questions", total_questions)
    p2.metric("Completed", completed_count)
    p3.metric("Remaining", remaining_count)

    st.info(
        f"Current batch size: {batch_size} questions. "
        "Each completed question can use two Gemini API requests."
    )

    if st.button(
        "▶️ Run Answer Evaluation",
        type="primary",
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

                if not results.empty:

                    results.to_csv(
                        answer_report_path,
                        index=False
                    )

                    st.success("Evaluation batch processed.")

                    st.markdown("#### Evaluation Results")

                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True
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
                        if (
                            not completed.empty
                            and "faithfulness_score_0_5" in completed.columns
                        )
                        else pd.Series(dtype=float)
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Completed Evaluations",
                        len(completed)
                    )

                    c2.metric(
                        "Mean Faithfulness Score",
                        (
                            f"{valid_scores.mean():.2f}/5"
                            if not valid_scores.empty
                            else "N/A"
                        )
                    )

                    c3.metric(
                        "Failed Evaluations",
                        len(failed)
                    )

                    if not quota_errors.empty:

                        st.error(
                            "Gemini API quota exhausted. "
                            "Completed results have been preserved. "
                            "Wait for quota reset before continuing."
                        )

                    st.download_button(
                        "⬇️ Download Answer Evaluation CSV",
                        results.to_csv(index=False),
                        file_name="answer_faithfulness.csv",
                        mime="text/csv"
                    )

                    st.caption(
                        f"Report saved at: {answer_report_path}"
                    )

                    st.info(
                        "Refresh the page to update the dashboard progress."
                    )

                else:

                    st.warning(
                        "No new evaluation results were returned. "
                        "Check the saved report and API quota."
                    )

            except Exception as exc:

                st.error(
                    f"Evaluation could not be completed: {exc}"
                )

    # Previously saved results

    if not saved_results.empty:

        st.divider()

        st.markdown("#### Previously Saved Evaluation Results")

        st.dataframe(
            saved_results,
            use_container_width=True,
            hide_index=True
        )


        # EVALUATION ANALYTICS

        st.markdown("#### Evaluation Analytics")

        if "evaluation_status" in saved_results.columns:

            status_counts = saved_results[
                "evaluation_status"
            ].value_counts()

            st.markdown("##### Evaluation Status Breakdown")
            st.bar_chart(status_counts)

        if "faithfulness_score_0_5" in saved_results.columns:

            scores = pd.to_numeric(
                saved_results["faithfulness_score_0_5"],
                errors="coerce"
            ).dropna()

            if not scores.empty:

                st.markdown("##### Faithfulness Score Distribution")

                score_counts = (
                    scores.value_counts()
                    .sort_index()
                    .rename_axis("Score")
                    .to_frame("Number of Questions")
                )

                st.bar_chart(score_counts)

                a1, a2, a3 = st.columns(3)

                a1.metric("Average Score", f"{scores.mean():.2f}/5")
                a2.metric("Highest Score", f"{scores.max():.1f}/5")
                a3.metric("Lowest Score", f"{scores.min():.1f}/5")

        st.download_button(
            "⬇️ Download Saved Evaluation Report",
            saved_results.to_csv(index=False),
            file_name="answer_faithfulness.csv",
            mime="text/csv",
            key="download_saved_evaluation"
        )

    if remaining_count == 0 and total_questions > 0:

        st.success(
            "All questions in the evaluation dataset "
            "have completed evaluations."
        )



# ==================================================
# TAB 4: METHODOLOGY
# ==================================================

with tab_about:

    st.markdown("### RAGTrust Architecture")

    st.caption(
        "Understanding the architecture, technologies and evaluation "
        "workflow behind the RAGTrust platform."
    )

    st.markdown("#### System Architecture")

    stages = [
        ("01 | Document Ingestion", "PDF and TXT documents are loaded from the knowledge base."),
        ("02 | Text Processing", "Documents are divided into overlapping text chunks."),
        ("03 | Embedding Generation", "Sentence Transformers converts chunks into vector representations."),
        ("04 | Vector Database", "FAISS indexes the vectors and performs similarity retrieval."),
        ("05 | Context Retrieval", "The most relevant chunks are selected using Top-K similarity search."),
        ("06 | Answer Generation", "Gemini generates answers using the retrieved evidence."),
        ("07 | Quality Evaluation", "Retrieval experiments and an LLM judge help assess system quality."),
        ("08 | Failure Analysis", "Saved reports support inspection of retrieval misses and unsupported answers.")
    ]

    for heading, description in stages:
        with st.container(border=True):
            st.markdown(f"**{heading}**")
            st.write(description)

    st.divider()

    st.markdown("#### Technology Stack")

    technologies = [
        ("Frontend and Dashboard", "Streamlit"),
        ("Programming Language", "Python"),
        ("Document Processing", "PDF and TXT ingestion"),
        ("Embedding Model", "Sentence Transformers - all-MiniLM-L6-v2"),
        ("Vector Search", "FAISS"),
        ("Generative AI", "Google Gemini"),
        ("Data Analysis", "Pandas"),
        ("Visualization", "Streamlit charts")
    ]

    st.dataframe(
        pd.DataFrame(
            technologies,
            columns=["Component", "Technology"]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown("#### Evaluation Methodology")

    with st.expander("1. Retrieval Hit Rate", expanded=True):
        st.write(
            "Measures whether at least one expected source document "
            "appears among the retrieved Top-K results."
        )
        st.latex(
            r"Hit\ Rate = \frac{Successful\ Retrievals}{Total\ Questions} \times 100"
        )

    with st.expander("2. Chunk Configuration Comparison"):
        st.write(
            "Compares different chunk sizes while keeping the retrieval "
            "evaluation dataset and Top-K setting consistent."
        )
        st.write(
            "Current tested chunk sizes: 300, 500 and 800 words."
        )

    with st.expander("3. Answer Faithfulness"):
        st.write(
            "An LLM judge estimates whether a generated answer is "
            "supported by the retrieved evidence. Scores are automated "
            "estimates and should not be treated as independent proof."
        )

    with st.expander("4. Failure Analysis"):
        st.write(
            "Saved evaluation results can be inspected for retrieval "
            "misses, unsupported claims, evaluation errors and API "
            "quota limitations."
        )

    st.divider()

    st.markdown("#### Current Retrieval Experiment Findings")

    findings = [
        ("300 words", "30 / 30", "100%"),
        ("500 words", "30 / 30", "100%"),
        ("800 words", "30 / 30", "100%")
    ]

    st.dataframe(
        pd.DataFrame(
            findings,
            columns=["Chunk Size", "Expected Source Hits", "Hit Rate"]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "All three tested configurations achieved the same retrieval "
        "hit rate. Additional metrics are needed to determine whether "
        "one configuration performs better."
    )

    st.divider()

    st.markdown("#### Limitations and Considerations")

    limitations = [
        "Expected source labels may be incomplete.",
        "Embedding similarity does not guarantee semantic relevance.",
        "LLM judges can produce inconsistent evaluations.",
        "PDF extraction may lose tables and document formatting.",
        "Gemini API quotas can restrict evaluation throughput.",
        "A high faithfulness score does not independently establish factual correctness.",
        "The current retrieval hit-rate results do not measure ranking quality."
    ]

    for limitation in limitations:
        st.markdown(f"- {limitation}")

    st.divider()

    st.markdown("#### Future Improvements")

    improvements = [
        "Add precision@K, recall@K and Mean Reciprocal Rank.",
        "Compare multiple embedding models.",
        "Evaluate retrieval latency and computational cost.",
        "Add more comprehensive answer-quality metrics.",
        "Improve failure categorization and reporting.",
        "Expand the evaluation dataset."
    ]

    for improvement in improvements:
        st.markdown(f"- {improvement}")

    st.divider()

    st.caption(
        "RAGTrust | Intelligent RAG Evaluation, Configuration "
        "Comparison and Failure Analysis"
    )
