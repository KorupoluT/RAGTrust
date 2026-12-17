# 🧪 RAGTrust
### Intelligent RAG Evaluation, Configuration Comparison & Failure Analysis

RAGTrust is a Retrieval-Augmented Generation (RAG) evaluation platform designed to analyze retrieval performance, assess answer faithfulness, compare retrieval configurations, and identify potential failures in document-based question answering systems.

Unlike a basic document chatbot, RAGTrust focuses on evaluating how reliably a RAG pipeline retrieves information and generates answers grounded in the provided knowledge base.

## 🚀 Key Features

- **Document-based Question Answering:** Ask questions using an uploaded or configured knowledge base.
- **Retrieval Experiments:** Compare different chunk sizes and retrieval configurations.
- **Expected-Source Validation:** Check whether expected source documents appear in the retrieved results.
- **Faithfulness Evaluation:** Use an LLM-based judge to assess whether generated answers are supported by retrieved context.
- **Evaluation Progress Tracking:** Track completed and remaining evaluation questions.
- **Failure Analysis:** Document retrieval, generation, and evaluation issues.
- **Report Generation:** Save evaluation results as CSV files for further analysis.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Programming Language | Python |
| Embedding Model | Sentence Transformers – all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| LLM | Google Gemini |
| Data Processing | Pandas |
| Configuration | Python dotenv |
| Reports | CSV |

## 🏗️ System Architecture

```text
          Knowledge Base
                 |
                 v
          Document Loading
                 |
                 v
           Text Chunking
                 |
                 v
        Sentence Embeddings
                 |
                 v
           FAISS Index
                 |
                 v
         Similarity Search
                 |
                 v
        Retrieved Context
                 |
                 v
          Gemini LLM
                 |
                 v
          Generated Answer
                 |
                 v
       Faithfulness Evaluation
                 |
                 v
        Reports & Analysis
```

## 📊 Evaluation Methodology

RAGTrust evaluates the RAG pipeline through two main experiments.

### 1. Retrieval Evaluation

Different chunk sizes are compared:

- 300
- 500
- 800

For each question, the system checks whether at least one expected source document appears among the top retrieved results.

**Retrieval Hit Rate:**

```text
Retrieval Hit Rate =
(Number of questions with an expected source retrieved
 / Number of questions with expected source labels)
 × 100
```

### 2. Answer Faithfulness Evaluation

The system generates answers from retrieved context and uses a Gemini-based judge to assess whether the answer is supported by that context.

The evaluation records:
- Generated answer
- Retrieved source documents
- Faithfulness score (0–5)
- Judge explanation
- Evaluation status

## 📈 Current Experimental Results

### Retrieval Experiment

Test dataset: 30 questions  
Top-K: 5

| Chunk Size | Retrieval Hits | Hit Rate |
|---|---:|---:|
| 300 | 30/30 | 100% |
| 500 | 30/30 | 100% |
| 800 | 30/30 | 100% |

All three configurations retrieved at least one expected source document for every tested question.

### Answer Evaluation

| Metric | Current Result |
|---|---:|
| Total questions | 30 |
| Completed evaluations | 8 |
| Remaining evaluations | 22 |
| Mean faithfulness score | 5.0/5 |

**Note:** Answer evaluation is currently incomplete because of Gemini API quota limitations. The faithfulness score represents only the eight completed evaluations and is not proof of perfect answer quality.

## 📁 Project Structure

```text
RAGTrust/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── failure_analysis.md
├── run_retrieval_eval.py
│
├── data/
│   ├── knowledge_base/
│   └── eval/
│       └── questions.json
│
├── ragtrust/
│   ├── config.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── generation.py
│   └── evaluation.py
│
└── reports/
    └── generated/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd RAGTrust
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1