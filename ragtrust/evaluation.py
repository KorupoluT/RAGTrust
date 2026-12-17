
import json
from pathlib import Path

import pandas as pd

from .ingest import chunk_documents
from .retrieval import VectorRetriever
from .generation import generate_answer, judge_faithfulness


REPORT_PATH = Path("reports/generated/answer_faithfulness.csv")


def load_questions(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieval_experiment(
    documents,
    questions,
    chunk_sizes=(300, 500, 800),
    top_k=5
):
    """Compare retrieval configurations using expected source labels."""

    rows = []

    for size in chunk_sizes:
        chunks = chunk_documents(
            documents,
            chunk_size=size,
            overlap=max(20, size // 6)
        )

        retriever = VectorRetriever().fit(chunks)

        for item in questions:
            retrieved = retriever.search(
                item["question"],
                top_k=top_k
            )

            retrieved_sources = {
                r["source"] for r in retrieved
            }

            expected = set(item.get("expected_sources", []))

            hit = (
                bool(retrieved_sources.intersection(expected))
                if expected else None
            )

            rows.append({
                "chunk_size": size,
                "top_k": top_k,
                "question_id": item["id"],
                "question": item["question"],
                "expected_sources": ";".join(sorted(expected)),
                "retrieved_sources": ";".join(sorted(retrieved_sources)),
                "retrieval_hit": hit
            })

    details = pd.DataFrame(rows)

    summary = (
        details.groupby(
            ["chunk_size", "top_k"],
            as_index=False
        )
        .agg(
            total_questions=("question_id", "count"),
            evaluated_questions=("retrieval_hit", "count"),
            retrieval_hits=("retrieval_hit", "sum")
        )
    )

    summary["retrieval_hit_rate"] = (
        summary["retrieval_hits"]
        / summary["evaluated_questions"].replace(0, pd.NA)
    )

    return summary, details


def is_quota_error(error):
    """Identify Gemini API quota exhaustion."""

    message = str(error).upper()

    return (
        "429" in message
        or "RESOURCE_EXHAUSTED" in message
        or "QUOTA EXCEEDED" in message
    )


def answer_evaluation(
    documents,
    questions,
    chunk_size=500,
    top_k=5,
    max_questions=5
):
    """
    Evaluate new questions without repeating completed questions.

    Keeps the latest record for each question ID.
    Saves results after every attempt.
    """

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load previously saved results.
    if REPORT_PATH.exists():
        previous_results = pd.read_csv(REPORT_PATH)
    else:
        previous_results = pd.DataFrame()

    # Remove duplicate records, keeping the latest attempt.
    if not previous_results.empty:
        previous_results = previous_results.drop_duplicates(
            subset=["question_id"],
            keep="last"
        ).reset_index(drop=True)

    # Identify successfully completed questions.
    completed_ids = set()

    if (
        not previous_results.empty
        and "evaluation_status" in previous_results.columns
    ):
        completed_ids = set(
            previous_results.loc[
                previous_results["evaluation_status"] == "completed",
                "question_id"
            ].astype(str)
        )

    elif (
        not previous_results.empty
        and "question_id" in previous_results.columns
    ):
        completed_ids = set(
            previous_results["question_id"].astype(str)
        )

    # Select only questions that have not been completed.
    remaining_questions = [
        item for item in questions
        if str(item["id"]) not in completed_ids
    ]

    selected_questions = remaining_questions[:max_questions]

    if not selected_questions:
        return previous_results

    # Prepare document retrieval.
    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=80
    )

    retriever = VectorRetriever().fit(chunks)

    results = previous_results.copy()

    # Evaluate selected questions.
    for item in selected_questions:

        retrieved = retriever.search(
            item["question"],
            top_k=top_k
        )

        answer = ""
        score = None
        reason = ""
        status = "completed"

        try:
            answer = generate_answer(
                item["question"],
                retrieved
            )

            judge = judge_faithfulness(
                item["question"],
                answer,
                retrieved
            )

            score = judge["score"]
            reason = judge["reason"]

        except Exception as error:

            if is_quota_error(error):
                status = "quota_exceeded"
                reason = (
                    "Gemini API quota exhausted. "
                    "Evaluation stopped."
                )
            else:
                status = "error"
                reason = str(error)

        new_row = {
            "question_id": item["id"],
            "question": item["question"],
            "answer": answer,
            "retrieved_sources": ";".join(
                sorted({r["source"] for r in retrieved})
            ),
            "faithfulness_score_0_5": score,
            "judge_reason": reason,
            "evaluation_status": status
        }

        results = pd.concat(
            [results, pd.DataFrame([new_row])],
            ignore_index=True
        )

        # Keep only the latest attempt for each question.
        results = results.drop_duplicates(
            subset=["question_id"],
            keep="last"
        ).reset_index(drop=True)

        # Save immediately to preserve progress.
        results.to_csv(
            REPORT_PATH,
            index=False
        )

        # Stop if Gemini quota is exhausted.
        if status == "quota_exceeded":
            break

    return results
