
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
    """Identify Gemini API quota and rate-limit errors."""

    message = str(error).upper()

    return (
        "429" in message
        or "RESOURCE_EXHAUSTED" in message
        or "QUOTA EXCEEDED" in message
        or "RATE LIMIT" in message
    )


def save_results(results):
    """Save evaluation results immediately."""

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        REPORT_PATH,
        index=False
    )


def answer_evaluation(
    documents,
    questions,
    chunk_size=500,
    top_k=5,
    max_questions=5
):
    """
    Evaluate questions without repeating completed evaluations.

    Features:
    - Keeps the latest attempt for each question ID.
    - Saves progress after every attempt.
    - Preserves actual API error messages.
    - Reuses generated answers when only judging needs retrying.
    - Stops when Gemini quota is exhausted.
    """

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load previous evaluation results.
    if REPORT_PATH.exists():
        previous_results = pd.read_csv(REPORT_PATH)
    else:
        previous_results = pd.DataFrame()

    # Remove duplicate question records.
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

    # Select questions that still need evaluation.
    remaining_questions = [
        item for item in questions
        if str(item["id"]) not in completed_ids
    ]

    selected_questions = remaining_questions[:max_questions]

    if not selected_questions:
        return previous_results

    # Build the retrieval system.
    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=80
    )

    retriever = VectorRetriever().fit(chunks)

    results = previous_results.copy()

    # Store previous records for possible answer reuse.
    previous_records = {}

    if not previous_results.empty:
        previous_records = {
            str(row["question_id"]): row
            for _, row in previous_results.iterrows()
        }

    # Evaluate selected questions.
    for item in selected_questions:

        question_id = str(item["id"])

        print(f"\nEvaluating {question_id}...")

        answer = ""
        score = None
        reason = ""
        status = "completed"
        retrieved = []

        try:
            # Retrieve relevant document chunks.
            retrieved = retriever.search(
                item["question"],
                top_k=top_k
            )

            # Reuse an earlier generated answer if available.
            old_record = previous_records.get(question_id, {})

            old_answer = old_record.get("answer", "")

            reuse_answer = (
                isinstance(old_answer, str)
                and bool(old_answer.strip())
                and old_record.get("evaluation_status")
                == "quota_exceeded"
            )

            if reuse_answer:
                answer = old_answer

                print(
                    f"Reusing saved answer for {question_id}. "
                    "Skipping answer generation."
                )

            else:
                answer = generate_answer(
                    item["question"],
                    retrieved
                )

            # Evaluate answer faithfulness.
            judge = judge_faithfulness(
                item["question"],
                answer,
                retrieved
            )

            score = judge["score"]
            reason = judge["reason"]

            print(
                f"{question_id} completed. "
                f"Faithfulness score: {score}/5"
            )

        except Exception as error:

            # Preserve the real API error.
            reason = str(error)

            if is_quota_error(error):
                status = "quota_exceeded"

                print("\nGEMINI API QUOTA ERROR:")
                print(reason)

                print(
                    "\nEvaluation stopped. "
                    "Existing results have been preserved."
                )

            else:
                status = "error"

                print("\nEVALUATION ERROR:")
                print(reason)

        # Prepare the latest evaluation record.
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

        # Replace the previous attempt for this question.
        results = pd.concat(
            [
                results,
                pd.DataFrame([new_row])
            ],
            ignore_index=True
        )

        results = results.drop_duplicates(
            subset=["question_id"],
            keep="last"
        ).reset_index(drop=True)

        # Save after every attempt.
        save_results(results)

        print(f"Saved {question_id}: {status}")

        # Stop immediately after a quota error.
        if status == "quota_exceeded":
            break

    return results
