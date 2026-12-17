# Failure Analysis – RAGTrust

## 1. Experiment Setup

- **Dataset:** RAGTrust sample knowledge base
- **Number of source documents:** 25
- **Number of evaluation questions:** 30
- **Embedding model:** all-MiniLM-L6-v2
- **Vector search:** FAISS
- **Generation and evaluation model:** Gemini 3.8 Flash
- **Retrieval configurations compared:**
  - Chunk size: 300, 500, and 800
  - Top-K: 5
- **Answer evaluation configuration:** Chunk size 500, Top-K 5
- **Evaluation approach:** Expected-source retrieval validation and LLM-as-judge faithfulness scoring.

## 2. Observed Failures

| Failure ID | Question ID | Stage | Expected Behaviour | Actual Behaviour | Likely Cause |
|---|---|---|---|---|---|
| F-01 | Q08, Q09 | Evaluation | Complete answer generation and faithfulness evaluation | Gemini API quota was exhausted, interrupting evaluation | API request quota limitation |
| F-02 | Q08 | Evaluation / Result tracking | Maintain one latest evaluation record per question | An earlier failed attempt and a later successful attempt appeared as separate CSV rows | Retry records were not initially deduplicated |

### Failure F-01: API quota exhaustion

The evaluation process requires Gemini API requests for answer generation and faithfulness judging. During the evaluation batch, the API quota was exhausted. This resulted in incomplete evaluations for affected questions.

This was an infrastructure limitation rather than evidence of a retrieval or answer-generation failure.

### Failure F-02: Duplicate evaluation records

Question Q08 initially received a quota-exceeded status. After a subsequent successful attempt, both records appeared in the CSV report.

The evaluation logic was updated to retain the latest record for each question ID and skip questions that have already been completed.

## 3. Root-Cause Analysis

### 3.1 API quota limitation
- **Stage:** Evaluation
- **Cause:** Gemini API request limits.
- **Impact:** Evaluation could not complete all 30 questions.
- **Resolution:** Added quota-error detection and stopped processing when the quota was exhausted.

### 3.2 Duplicate result tracking
- **Stage:** Evaluation and reporting
- **Cause:** Previous attempts were not consistently deduplicated.
- **Impact:** The same question could appear more than once in the CSV.
- **Resolution:** Added duplicate removal using question IDs while retaining the latest attempt.

No confirmed retrieval or generation failure has been established from the current experiments.

## 4. Changes Made

| Change | Reason | Validation |
|---|---|---|
| Incremental CSV saving | Preserve results after each question | Results remain available after interrupted evaluation |
| Completed-question tracking | Avoid repeating successful evaluations | Previously completed questions are skipped |
| Duplicate removal | Prevent multiple latest records for one question | Q08 retains its successful result |
| Quota-error detection | Stop safely when API quota is exhausted | Evaluation stops after a quota error |
| Batch evaluation | Control the number of questions processed per run | Evaluation can continue in smaller batches |

## 5. Before/After Results

### 5.1 Retrieval experiment results

The retrieval experiment evaluated 30 questions under three chunk-size configurations, using Top-K = 5.

| Chunk Size | Questions | Retrieval Hits | Retrieval Hit Rate |
|---|---:|---:|---:|
| 300 | 30 | 30 | 100% |
| 500 | 30 | 30 | 100% |
| 800 | 30 | 30 | 100% |

**Interpretation:**

All three configurations retrieved at least one expected source document within the top five results for every tested question.

No configuration demonstrated a higher retrieval hit rate than the others. This result does not establish that all retrieved passages were equally relevant or that the generated answers were correct.

### 5.2 Answer faithfulness results

- Total evaluation questions: 30
- Successfully evaluated questions: 8
- Remaining questions: 22
- Mean faithfulness score among completed questions: 5.0/5
- Completed questions with a score of 5.0: 8
- Evaluation status: Incomplete due to Gemini API quota exhaustion.

**Interpretation:**

The eight completed evaluations received a faithfulness score of 5.0/5 from the LLM judge. These results are preliminary and should not be treated as proof of perfect answer quality across the entire dataset.

### 5.3 Before/after comparison

The main improvement so far is in evaluation reliability and result tracking, rather than measured model accuracy.

- Before: Interrupted evaluations could leave duplicate records or repeat completed questions.
- After: The updated evaluation logic saves progress incrementally, skips completed question IDs, and retains the latest attempt.

A complete before/after accuracy comparison has not yet been established.

## 6. Limitations

1. LLM-as-judge scores are not independent factual verification.
2. Retrieval hit rate depends on the quality of expected-source labels.
3. Results apply only to the tested documents and questions.
4. PDF extraction can miss tables, diagrams, and multi-column layouts.
5. A high retrieval hit rate does not guarantee that the most relevant passage is ranked first.
6. The current faithfulness evaluation is incomplete because of API quota limitations.
7. The evaluation dataset may not represent every real-world RAG use case.
8. The current experiments do not establish statistical significance between chunk-size configurations.

## 7. Future Improvements

1. Complete the remaining 22 answer evaluations.
2. Compare faithfulness scores across different retrieval configurations.
3. Evaluate retrieval precision and ranking quality in addition to hit rate.
4. Add more diverse questions, including questions with missing answers.
5. Test how chunk overlap affects retrieval performance.
6. Explore alternative embedding models.
7. Add human-reviewed answer evaluation to complement LLM-as-judge scoring.
8. Improve handling of API failures and retry limits.

---

**Conclusion**

RAGTrust currently demonstrates a working retrieval evaluation pipeline with three tested chunk-size configurations and an incremental answer-evaluation workflow.

The retrieval experiments achieved a 100% expected-source hit rate across the 30-question test set for all three configurations. Eight answer evaluations have been completed, with a mean LLM-judged faithfulness score of 5.0/5.

Further evaluation is required before drawing conclusions about overall answer quality or selecting a best-performing configuration.