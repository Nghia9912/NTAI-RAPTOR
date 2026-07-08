# NTAI-RAPTOR Enterprise RAG System

**NTAI-RAPTOR** is a breakthrough enterprise-grade RAG (Retrieval-Augmented Generation) system designed to overcome the three biggest bottlenecks of standard RAG architectures: retrieval latency, role-based access control (RBAC), and cross-document reasoning capabilities.

## 🔥 Technical Breakthroughs

1. **Noun-based Type-ahead Anticipatory Ingestion (NTAI)**
   Shifts the retrieval paradigm from synchronous to asynchronous. The system prefetches context into cache while the user is typing. A 300ms debouncer window and a hybrid static/Intent Classification (WebAssembly ONNX INT8) filter ensure optimization and spam prevention.
2. **Recursive Abstractive Processing for Tree-Organized Retrieval (RAPTOR)**
   Systematizes unstructured data through GMM and UMAP clustering algorithms. Uses LLMs to summarize document clusters into parent nodes, forming a multi-layered knowledge tree that excels at broad, cross-document queries.

## 🏗️ System Architecture

The system follows the Separation of Concerns principle, divided into 4 main layers:
- **Client & Edge Processing**: Keystroke listener, Intent processing via WebAssembly.
- **Security & Caching Layer**: Ephemeral pipeline (Zero-Logging Policy), Cache management (Vector Drift Cache Invalidation) based on Cosine distance.
- **Offline Ingestion Layer**: RAPTOR Tree Builder & Change Data Capture (CDC) - updating leaf nodes and bottom-up summary propagation.
- **Online Retrieval Layer**: Early-Binding RBAC applied at the Vector Database level. Hybrid Search (Dense + Sparse) & Re-ranking via Cross-Encoder.

## 🛠️ Tech Stack

- **Language**: Python
- **Framework**: LlamaIndex
- **Vector Database**: Qdrant
- **LLMs & Embeddings**: Ollama (phi3 / llama3) & HuggingFace (BAAI/bge-small-en-v1.5)
- **Evaluation**: Ragas

## 🚀 Installation Guide (Phase 1: Benchmark Foundation)

### Prerequisites:
- Python 3.10+
- Docker & Docker Compose (for Qdrant)
- Ollama (installed locally)

### 1. Initialize Environment
```bash
# Clone repository
git clone https://github.com/your-username/NTAI-RAPTOR.git
cd NTAI-RAPTOR

# Create virtual environment and activate
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Infrastructure Setup (Local)
Start Qdrant Vector Database using Docker:
```bash
docker run -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage:z qdrant/qdrant
```

Pull Ollama model:
```bash
ollama run phi3
```

Create a `.env` file (refer to the source code for keys, or `.env.example`). Default configuration uses `localhost:6333` and HF model `BAAI/bge-small-en-v1.5`.

### 3. Data Preparation
- Copy your internal PDF or Text documents to the `data/raw/` directory.
- Update the standard evaluation dataset in `data/golden_dataset.json`.

### 4. Running the System

**Run Ingestion Pipeline:** Read documents, chunk, and push to Qdrant
```bash
python -m src.ingestion.pipeline
```

**Run Retrieval Engine:** Interactive Console Testing
```bash
python -m src.retrieval.engine
```

**Run Ragas Evaluation:** Evaluate Baseline performance (P95 Latency, Context Recall, etc.)
```bash
python -m src.evaluation.run_ragas
```

---
*The project is currently in Phase 1 (Benchmark Setup). NTAI and RAPTOR Tree features are planned for subsequent phases.*
