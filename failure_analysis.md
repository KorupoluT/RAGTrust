# RAGTrust – Failure Analysis

## 1. Experiment Setup

| Parameter | Configuration |
|---|---|
| Knowledge base | 25 source documents |
| Evaluation dataset | 30 questions |
| Embedding model | all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Generation and evaluation | Google Gemini |
| Chunk sizes tested | 300, 500, 800 |
| Top-K | 5 |
| Evaluation methods | Expected-source validation and LLM-as-judge faithfulness scoring |

## 2. Identified Failures

| ID | Failure | Root Cause | Impact |
|---|---|---|---|
| F-01 | Evaluation stopped before all questions were processed | Gemini API quota exhaustion | Only 8 of 30 evaluations completed |
| F-02 | Duplicate records appeared for Q08 | Earlier failed and later successful attempts were both recorded | Inaccurate progress and result reporting |

### Root-cause analysis and corrective actions

**F-01 – API quota exhaustion:** Answer generation and faithfulness judging require Gemini API requests. The available quota was exhausted during evaluation. Quota-error detection and controlled batch processing were implemented to stop execution safely.

**F-02 – Duplicate evaluation records:** Q08 initially received a quota-exceeded status and later completed successfully. Evaluation tracking was updated to retain the latest record per question ID, save progress incrementally, and skip previously completed questions.

These were confirmed evaluation and reporting failures. No confirmed retrieval or generation failure has been established by the current experiments.

## 3. Experimental Results

### Retrieval configuration comparison

Test dataset: 30 questions | Top-K: 5

| Chunk Size | Retrieval Hits | Hit Rate |
|---|---:|---:|
| 300 | 30/30 | 100% |
| 500 | 30/30 | 100% |
| 800 | 30/30 | 100% |

All configurations retrieved at least one expected source for every test question. The results show equal expected-source hit rates, not equal ranking quality or answer correctness.

### Answer faithfulness evaluation

| Metric | Result |
|---|---:|
| Total questions | 30 |
| Completed evaluations | 8 |
| Remaining evaluations | 22 |
| Mean faithfulness score | 5.0/5 |

The score represents eight completed LLM-judge evaluations only. It is preliminary and does not establish perfect factual accuracy.

## 4. Improvements Implemented

- Incremental CSV saving to preserve evaluation progress.
- Completed-question tracking to avoid unnecessary re-evaluation.
- Duplicate removal using question IDs.
- Quota-error detection to stop interrupted batches safely.
- Configurable batch processing for controlled evaluation runs.

The improvements address evaluation reliability and result tracking. A measured before-and-after accuracy improvement has not yet been established.

## 5. Limitations and Future Work

- Complete the remaining 22 answer evaluations.
- Add Precision@K, Recall@K and MRR to assess retrieval quality more comprehensively.
- Compare answer faithfulness across retrieval configurations.
- Introduce human-reviewed evaluation alongside LLM judging.
- Test more diverse questions, including questions with no answer in the knowledge base.
- Investigate chunk overlap and alternative embedding models.

## Conclusion

RAGTrust demonstrates a working RAG evaluation pipeline with three retrieval configurations. All achieved a 100% expected-source hit rate on the current 30-question dataset. The evaluation workflow also incorporates incremental saving, duplicate handling and API quota detection.

Further testing is required to complete answer evaluation and establish broader conclusions about retrieval quality and answer reliability.
