# 🧪 RAGTrust
### Intelligent RAG Evaluation, Configuration Comparison & Failure Analysis

RAGTrust is an interactive Retrieval-Augmented Generation (RAG) evaluation platform built to investigate the reliability of document-based question-answering systems.

Unlike a conventional RAG chatbot, RAGTrust focuses on evaluating the quality of retrieval, measuring answer faithfulness, comparing retrieval configurations, and identifying potential pipeline failures.

The platform combines semantic search, vector retrieval, LLM-based evaluation, and analytical dashboards to make RAG system performance easier to understand.

## 🚀 Key Features

- **Document-Based Question Answering:** Ask questions using a configured knowledge base.
- **Semantic Retrieval:** Retrieve relevant document chunks using sentence embeddings and FAISS.
- **Retrieval Experiments:** Compare different chunk sizes and retrieval configurations.
- **Expected-Source Validation:** Measure whether expected source documents appear in retrieved results.
- **Faithfulness Evaluation:** Use a Gemini-based LLM judge to assess whether generated answers are supported by retrieved context.
- **Evaluation Progress Tracking:** Monitor completed, remaining, and evaluated questions.
- **Failure Analysis:** Identify potential retrieval, generation, and evaluation issues.
- **Analytics Dashboard:** Visualize retrieval performance and answer evaluation results.
- **Report Generation:** Save experiment and evaluation results in CSV format.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Frontend and Dashboard | Streamlit |
| Programming Language | Python |
| Embedding Model | Sentence Transformers – all-MiniLM-L6-v2 |
| Vector Database / Search | FAISS |
| Large Language Model | Google Gemini |
| Data Processing | Pandas |
| Environment Configuration | Python-dotenv |
| Visualization | Streamlit Charts |
| Evaluation Reports | CSV |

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
           Analytics & Reports
```

## 🔍 Core Evaluation Modules

### 1. Retrieval Evaluation

RAGTrust compares retrieval configurations using different chunk sizes:

- 300
- 500
- 800

For each test question, the system checks whether at least one expected source document appears among the top retrieved results.

**Retrieval Hit Rate Formula:**

```text
Retrieval Hit Rate =
(Number of questions with an expected source retrieved
 / Total number of questions with expected source labels)
 × 100
```

This metric measures expected-source retrieval coverage. It does not independently establish ranking quality or answer correctness.

### 2. Answer Faithfulness Evaluation

RAGTrust evaluates whether generated answers are supported by the retrieved context.

A Gemini-based evaluator assesses the generated answer and records:

- Generated answer
- Retrieved source documents
- Faithfulness score (0–5)
- Evaluation explanation
- Evaluation status

The evaluation results are stored for further analysis.

### 3. Failure Analysis

The platform helps investigate potential problems across the RAG pipeline, including:

- Missing expected source documents
- Irrelevant retrieved context
- Unsupported generated answers
- Incomplete evaluations
- API quota and execution errors

## 📊 Experimental Results

### Retrieval Configuration Comparison

**Test Dataset:** 30 questions  
**Top-K:** 5

| Chunk Size | Retrieval Hits | Hit Rate |
|---|---:|---:|
| 300 | 30/30 | 100% |
| 500 | 30/30 | 100% |
| 800 | 30/30 | 100% |

**Observation:** All three tested configurations retrieved at least one expected source document for every question in the test dataset.

The configurations achieved identical hit rates under this metric. Further experiments using ranking-sensitive metrics and different datasets would be needed to identify a better configuration.

### Answer Faithfulness Evaluation

| Metric | Current Result |
|---|---:|
| Total Questions | 30 |
| Completed Evaluations | 8 |
| Remaining Evaluations | 22 |
| Mean Faithfulness Score | 5.0/5 |

**Important:** Answer evaluation is currently incomplete due to Gemini API quota limitations. The mean score represents only the eight completed evaluations. It is an LLM-judge estimate, not independent proof of factual correctness.

## 🖥️ Application Modules

The Streamlit application contains four main sections:

1. **Ask Documents** – Query the configured knowledge base and inspect retrieved evidence.
2. **Retrieval Experiments** – Compare retrieval configurations and analyze saved experiment results.
3. **Answer Evaluation** – Track evaluation progress, faithfulness scores, and evaluation analytics.
4. **Methodology** – Understand the architecture, evaluation metrics, experimental findings, and limitations.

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
    ├── README.md
    └── generated/
```

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or a compatible version
- Git
- Google Gemini API key

### 1. Clone the repository

```powershell
git clone https://github.com/KorupoluT/RAGTrust.git
cd RAGTrust
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
pip install -r requirements.txt
```

### 5. Configure the Gemini API key

Create your environment file from the example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep your API key private. Never commit the `.env` file to GitHub.

### 6. Run the application

```powershell
streamlit run app.py
```

The application will open in your browser.

## 📈 Future Improvements

- Add additional retrieval metrics such as Precision@K, Recall@K, and MRR.
- Evaluate answer relevance and contextual precision.
- Support more embedding models and LLM providers.
- Add automated comparison of retrieval configurations.
- Improve failure classification and diagnostic reporting.
- Expand evaluation datasets for more comprehensive testing.

## 🎯 Project Objective

RAGTrust aims to move beyond simply generating answers from documents. It provides a structured way to investigate whether a RAG system retrieves appropriate evidence, generates context-supported answers, and performs consistently across different retrieval configurations.

**RAGTrust – Evaluating the reliability behind AI-generated answers.**

## 👨‍💻 Author

**Korupolu Thanush**  
B.Tech – Computer Science and Engineering  
Andhra University

[GitHub Repository](https://github.com/KorupoluT/RAGTrust)
