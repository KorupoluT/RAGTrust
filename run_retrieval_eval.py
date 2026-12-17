from ragtrust.config import KB_DIR, EVAL_FILE, REPORT_DIR
from ragtrust.ingest import load_documents
from ragtrust.evaluation import load_questions, retrieval_experiment

def main():
    docs = load_documents(KB_DIR)
    questions = load_questions(EVAL_FILE)
    summary, details = retrieval_experiment(docs, questions)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(REPORT_DIR / "retrieval_summary.csv", index=False)
    details.to_csv(REPORT_DIR / "retrieval_details.csv", index=False)
    print("\nSUMMARY\n", summary.to_string(index=False))
    print(f"\nReports saved to: {REPORT_DIR}")

if __name__ == "__main__":
    main()
