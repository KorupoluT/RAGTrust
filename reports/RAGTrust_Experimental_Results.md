# RAGTrust Experimental Results

## Retrieval Experiment

| Chunk Size | Top-K | Questions | Retrieval Hits | Hit Rate |
|---|---:|---:|---:|---:|
| 300 | 5 | 30 | 30 | 100% |
| 500 | 5 | 30 | 30 | 100% |
| 800 | 5 | 30 | 30 | 100% |

## Answer Faithfulness Evaluation

- Total evaluation questions: 30
- Successfully evaluated: 8
- Remaining: 22
- Average faithfulness score: 5.0/5
- Quota-exceeded records: 1

Note: Faithfulness results are preliminary because only 8 of 30 questions were evaluated. The mean score must not be interpreted as the final dataset score.

## Observation

All three retrieval configurations achieved a 100% expected-source hit rate at Top-K=5. This metric measures whether at least one expected source appeared in the retrieved top-five results. It does not establish ranking quality or answer correctness.

The faithfulness evaluation was interrupted by Gemini API free-tier quota exhaustion. The evaluation system preserves completed results and supports resuming incomplete questions.
