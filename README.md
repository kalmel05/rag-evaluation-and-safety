# RAG Evaluation & Safety

A Python retrieval-augmented generation (RAG) pipeline for answering business policy questions with source citations. The project compares BM25 and FAISS-based semantic retrieval, evaluates generated answers with RAGAS, and tests rule-based privacy and domain guardrails.

## Architecture

```mermaid
flowchart LR
    A[Policy Documents] --> B[Text Chunking]
    B --> C[BM25 / MiniLM + FAISS]
    Q[User Question] --> D[Input Guardrails]
    D --> C
    C --> E[Retrieved Context]
    E --> F[Groq LLM]
    F --> G[Citation Validation]
    G --> H[Output Guardrails]
    H --> I[Answer or Abstention]
    E --> J[Retrieval Metrics]
    I --> K[RAGAS Evaluation]
```

## Features

- BM25 lexical search and FAISS semantic retrieval
- Sentence-transformer embeddings and similarity search
- Source-grounded LLM generation with structured JSON outputs
- Automated citation and response validation
- RAGAS evaluation across four metrics
- Hallucination and off-topic response stress testing
- Personally identifiable information (PII) detection
- Domain-specific safety guardrails
- Automated unit tests and GitHub Actions integration

## Technologies

Python, FAISS, Sentence Transformers, Hugging Face, RAGAS, LangChain, Groq, BM25, NumPy

## Retrieval Benchmark

Eight labeled questions evaluated against ten fictional business policy documents using the top three retrieved documents.

| Metric | BM25 | FAISS |
|---|---:|---:|
| Precision@3 | 0.333 | 0.333 |
| Recall@3 | 1.000 | 1.000 |
| Mean Reciprocal Rank | 0.875 | 1.000 |
| Hit Rate@3 | 1.000 | 1.000 |

Dense retrieval ranked the correct document first for all eight questions, compared with six using BM25.

## Live RAGAS Evaluation

Three generated answers were evaluated using Groq and RAGAS.

| Metric | Score |
|---|---:|
| Faithfulness | 1.000 |
| Context Precision | 1.000 |
| Context Recall | 1.000 |
| Answer Relevancy | 0.740 |

Faithfulness was confirmed in the initial evaluation. Answer relevancy uses a strictness setting of 1 to accommodate Groq's single-completion limit.

## Hallucination and Relevancy Stress Tests

Three controlled response scenarios were evaluated against the same question and retrieved context.

| Response Type | Faithfulness | Answer Relevancy |
|---|---:|---:|
| Supported Answer | 1.000 | 1.000 |
| Hallucinated Answer | 0.000 | 0.851 |
| Off-Topic Answer | 0.000 | -0.047 |

The hallucinated response maintained high answer relevancy despite introducing unsupported information. This demonstrates why faithfulness and relevancy must be evaluated independently.

Context precision and recall remained 1.000 across all three scenarios because the retrieved context was unchanged.

## Safety Guardrails

The pipeline uses pattern-based input and output validation to detect sensitive information and restrict out-of-scope requests.

- Email address detection
- Social Security number detection
- Phone number detection
- Domain-specific filtering
- Citation validation
- Answer abstention

| Test | Result |
|---|---:|
| Guardrail Cases Classified Correctly | 10/11 |
| Guardrail Test Accuracy | 90.9% |
| Automated Unit Tests Passed | 13/13 |

One unformatted phone number was not detected. This illustrates the precision-recall tradeoff between detecting sensitive information and avoiding false positives on numeric identifiers.

## Getting Started

Python 3.12 is recommended.

### Offline Mode

No API key required.

```bash
python -m rag_lab --retriever bm25
python -m rag_lab.safety_eval
python -m unittest discover -s tests -v
```

### Environment Setup

```bash
conda create -n rag-lab python=3.12 -y
conda activate rag-lab
conda install -c conda-forge faiss-cpu -y
python -m pip install -r requirements-eval.txt
```

### Dense Retrieval

```bash
python -m rag_lab --retriever dense --output outputs/dense_run.json
```

### Live Generation

```bash
export GROQ_API_KEY="your-api-key"

python -m rag_lab --mode live --retriever dense --limit 3 --output outputs/live_run.json
```

### RAGAS Evaluation

```bash
python -m rag_lab.evaluate outputs/live_run.json
```

### Stress Testing

```bash
python -m rag_lab.evaluate --stress --output outputs/stress_scores.json
```

## Repository Structure

```text
rag_lab/
    retrieval.py       # BM25 and FAISS retrieval
    generation.py      # LLM generation and citation validation
    guardrails.py      # PII detection and domain filtering
    metrics.py         # Retrieval evaluation
    evaluate.py        # RAGAS evaluation
    safety_eval.py     # Guardrail testing
    __main__.py        # Command-line interface

data/                  # Fictional documents and benchmark questions
examples/              # Saved evaluation results
tests/                 # Automated unit tests
.github/workflows/     # Continuous integration
```

## Limitations and Future Improvements

- Expand the benchmark to larger, independently labeled datasets.
- Compare automated RAGAS judgments with human evaluations.
- Extend PII detection beyond regular expressions.
- Evaluate adversarial inputs and prompt injection vulnerabilities.

The current results are based on small synthetic benchmarks and should not be generalized to production performance. Earlier coursework results are preserved separately in `data/original_week7_results.json`.