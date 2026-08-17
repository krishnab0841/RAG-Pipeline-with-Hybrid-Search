# 🔍 RAG Pipeline — Hybrid Retrieval-Augmented Generation

A production-style, **fully local** Retrieval-Augmented Generation system for querying company/internal documents. No paid APIs required.

---

## 📋 Project Overview

This project implements a complete RAG pipeline that ingests documents (PDF, DOCX, TXT, Markdown), chunks them intelligently, stores embeddings in a vector database, performs hybrid retrieval using both dense vectors and BM25 keyword search, reranks results with a cross-encoder, and generates grounded answers with verifiable citations — all running 100% locally.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A[📄 Documents] --> B[Document Loader]
    B --> C[Text Extraction]
    C --> D[Cleaning & Metadata]
    D --> E[Structure-Aware Chunking]
    E --> F[Embedding Generation]
    E --> G[BM25 Indexing]
    F --> H[(Qdrant Vector DB)]
    G --> I[(BM25 Index)]

    J[❓ User Question] --> K[Query Embedding]
    K --> L[Dense Retrieval]
    H --> L
    J --> M[BM25 Retrieval]
    I --> M
    L --> N[Reciprocal Rank Fusion]
    M --> N
    N --> O[Cross-Encoder Reranking]
    O --> P[Top-K Context]
    P --> Q[Ollama LLM]
    Q --> R[Answer Generation]
    R --> S[Citation Extraction]
    S --> T[Citation Verification]
    T --> U[✅ Final Response]
```

---

## ✨ Features

| Feature | Description |
|---|---|
| **Multi-format Ingestion** | PDF, DOCX, TXT, Markdown |
| **Structure-Aware Chunking** | Respects sentence boundaries, preserves headings/pages |
| **Dense Retrieval** | Sentence Transformers embeddings → Qdrant similarity search |
| **BM25 Keyword Search** | rank-bm25 with persistence |
| **Hybrid Retrieval** | Reciprocal Rank Fusion (RRF) combining dense + BM25 |
| **Cross-Encoder Reranking** | Local BAAI/bge-reranker-base for precision |
| **Local LLM** | Ollama with configurable model (default: qwen2.5:7b) |
| **Grounded Answers** | Strict grounding prompt prevents hallucination |
| **Citation Verification** | Deterministic verification that citations map to real chunks |
| **Professional UI** | Clean web interface with drag-and-drop upload, chat, and source viewer |
| **Evaluation Framework** | Recall@K, MRR, grounded rate, citation accuracy |
| **Docker Ready** | `docker compose up` for full stack |

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic |
| Embeddings | `sentence-transformers` (BAAI/bge-small-en-v1.5) |
| Vector DB | Qdrant (Docker) |
| Keyword Search | rank-bm25 |
| Reranker | Cross-Encoder (BAAI/bge-reranker-base) |
| LLM | Ollama (qwen2.5:7b or any Ollama model) |
| PDF Parsing | PyMuPDF |
| DOCX Parsing | python-docx |
| Frontend | HTML, CSS, JavaScript (vanilla) |
| Containerization | Docker, Docker Compose |

---

## 📁 Project Structure

```
RAG-Pipeline/
├── app/
│   ├── main.py                  # FastAPI application entry point
│   ├── api/                     # API route handlers
│   │   ├── routes_documents.py  # Upload, list, delete documents
│   │   ├── routes_query.py      # Query endpoint
│   │   └── routes_health.py     # Health checks
│   ├── core/                    # Configuration, logging, exceptions
│   ├── ingestion/               # Document loading, parsing, chunking
│   ├── embeddings/              # Sentence Transformer embedding service
│   ├── retrieval/               # Dense, BM25, hybrid, RRF, reranker
│   ├── vectorstore/             # Qdrant client
│   ├── llm/                     # Ollama client and prompts
│   ├── citations/               # Citation generation and verification
│   ├── rag/                     # Pipeline orchestration
│   └── schemas/                 # Pydantic request/response models
├── frontend/                    # Web UI (index.html, style.css, app.js)
├── tests/                       # Unit and integration tests
├── evaluation/                  # Evaluation dataset and script
├── data/                        # Uploads and processed files
├── docker/                      # Docker-related configs
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Installation

### Prerequisites

- **Python 3.11+**
- **Docker & Docker Compose**
- **Ollama** (for local LLM inference)

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd RAG-Pipeline
```

### 2. Set Up Ollama

Install Ollama from [ollama.com](https://ollama.com):

```bash
# Start Ollama
ollama serve

# Pull the default model
ollama pull qwen2.5:7b
```

> **Changing the Model**: You can use any Ollama model. Just update `OLLAMA_MODEL` in your `.env` file:
> ```env
> OLLAMA_MODEL=llama3.1:8b
> # or
> OLLAMA_MODEL=mistral:7b
> # or
> OLLAMA_MODEL=phi3:mini
> ```

### 3. Set Up Qdrant (via Docker Compose)

Qdrant runs automatically via Docker Compose:

```bash
docker compose up qdrant -d
```

### 4. Configure Environment

```bash
cp .env.example .env
# Edit .env if you want to change any defaults
```

### 5. Install Python Dependencies

```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

---

## ▶️ Running Locally

### Option A: Docker Compose (Recommended)

```bash
# Make sure Ollama is running on the host
ollama serve

# Start everything
docker compose up --build
```

The API will be available at `http://localhost:8000` and the frontend is served from the same origin.

### Option B: Manual Start

```bash
# Terminal 1: Start Qdrant
docker compose up qdrant -d

# Terminal 2: Start Ollama
ollama serve

# Terminal 3: Start API
.\venv\Scripts\activate
$env:PYTHONPATH="."
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `frontend/index.html` in your browser (or visit `http://localhost:8000` if served by the API).

---

## 📡 API Documentation

### Health

```http
GET /health
```
Returns `{"status": "healthy"}`.

```http
GET /health/details
```
Returns per-component status (FastAPI, Qdrant, Ollama, embedding model, reranker).

### Documents

```http
POST /documents/upload
Content-Type: multipart/form-data
files: <file1>, <file2>, ...
```
Upload one or more documents (PDF, DOCX, TXT, MD).

```http
GET /documents
```
List all uploaded documents with metadata.

```http
DELETE /documents/{document_id}
```
Delete a document and all its chunks/vectors.

### Query

```http
POST /query
Content-Type: application/json

{
  "question": "What is the company's remote work policy?",
  "top_k": 5
}
```

**Response:**
```json
{
  "answer": "Employees may work remotely up to three days per week. [1]",
  "grounded": true,
  "citation_verified": true,
  "citations": [
    {
      "citation_id": 1,
      "document_name": "employee_handbook.pdf",
      "page": 12,
      "section": "Remote Work",
      "chunk_id": "doc_abc_chunk_0004",
      "text_snippet": "...remote work up to three days..."
    }
  ],
  "retrieval": {
    "dense_results": 20,
    "bm25_results": 20,
    "hybrid_results": 30,
    "reranked_results": 5,
    "top_reranker_score": 0.87
  }
}
```

---

## 📊 Example Workflow

```
1. Upload:  employee_handbook.pdf
2. System:  Extracts text → 45 chunks → embeddings → stored in Qdrant + BM25

3. Ask:     "What is the remote work policy?"
4. System:  Dense retrieval (20) + BM25 (20) → RRF fusion (30 unique) → Rerank → Top 5

5. Answer:  "Employees may work remotely up to three days per week
             with manager approval. [1]"

   Sources:
   [1] employee_handbook.pdf — Page 12 — Remote Work Eligibility
```

---

## 📈 Evaluation

### Dataset

Create evaluation questions in `evaluation/dataset.json`:

```json
[
  {
    "question": "What is the remote work policy?",
    "expected_source": "employee_handbook.pdf",
    "expected_page": 12,
    "expected_answer": "Employees may work remotely up to 3 days per week."
  }
]
```

### Run Evaluation

```bash
python evaluation/evaluate.py --dataset evaluation/dataset.json --top-k 5
```

### Metrics

| Metric | Description |
|---|---|
| Recall@K | % of queries where the expected source was retrieved |
| MRR | Mean Reciprocal Rank of the expected source |
| Grounded Rate | % of answers grounded in context |
| Citation Accuracy | % of answers with verified citations |
| Average Latency | End-to-end query time |

See [evaluation/README.md](evaluation/README.md) for details.

---

## ⚙️ Configuration

All configuration is via environment variables (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Qdrant connection URL |
| `QDRANT_COLLECTION` | `company_documents` | Collection name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL |
| `OLLAMA_MODEL` | `qwen2.5:7b` | LLM model name |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Reranker model |
| `DENSE_TOP_K` | `20` | Dense retrieval candidates |
| `BM25_TOP_K` | `20` | BM25 retrieval candidates |
| `RRF_K` | `60` | RRF fusion constant |
| `RERANK_TOP_K` | `5` | Final chunks after reranking |
| `RERANKER_THRESHOLD` | `0.15` | Minimum reranker score |
| `CHUNK_SIZE` | `800` | Target chunk size (words) |
| `CHUNK_OVERLAP` | `100` | Chunk overlap (words) |

---

## ⚠️ Limitations

- **Local LLM quality**: Smaller models (7B) may produce less nuanced answers than large cloud models. They work well for factual extraction but may struggle with complex reasoning.
- **First-request latency**: Embedding and reranker models are loaded on first use (~10-30s).
- **Hardware requirements**: Requires a machine capable of running Ollama (at least 8GB RAM for 7B models).
- **No OCR**: Scanned PDFs without text layers are not supported.
- **Single-language**: Optimized for English text.

---

## 🔮 Future Improvements

- [ ] Authentication and user management
- [ ] Conversation memory (multi-turn chat)
- [ ] Hybrid sparse vectors (SPLADE)
- [ ] Advanced semantic citation verification
- [ ] Document versioning
- [ ] OCR support for scanned PDFs
- [ ] Multimodal document support (images, tables)
- [ ] Streaming LLM responses
- [ ] Distributed deployment
- [ ] Admin dashboard with analytics

---

## 🧪 Testing

```bash
# Activate venv
.\venv\Scripts\activate

# Set PYTHONPATH
$env:PYTHONPATH="."

# Run all tests
pytest tests/ -v
```

Tests cover: chunking, BM25, RRF, citations, embeddings, and API endpoints.

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
