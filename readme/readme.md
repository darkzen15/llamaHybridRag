Markdown  
# 🚀 Hybrid GraphRAG Stack: Multi-Model Local RAG Engine
A production-grade, local **Retrieval-Augmented Generation (RAG)** system that combines dense vector similarity search with structured knowledge graph retrieval and automated entity deduplication. Built with **LlamaIndex**, **Ollama**, **Qdrant**, **Neo4j**, and **MongoDB**, this pipeline is optimized for high performance, memory efficiency, and handling massive documents locally without context window overflows, missing docstore errors, or request timeouts.
---
## 📌 Features
* **Hybrid Reciprocal Rank Fusion (RRF):** Queries vector embeddings and knowledge graph structures in parallel, merging and re-ranking results to capture both semantic similarity and explicit entity relationships.  
* **Hierarchical Parent-Child Chunking:** Automatically splits documents into small leaf nodes for precise vector matching while dynamically reconstructing larger parent nodes for rich LLM context synthesis.  
* **Persistent Document Store (MongoDB):** Solves the classic `ValueError: doc_id not found` error by storing parent nodes in a persistent MongoDB document store, ensuring context structures survive container restarts.  
* **Automated Graph Canonicalisation & Deduplication:** Runs a post-ingestion APOC Cypher routine inside Neo4j to merge case-insensitive duplicate entities and re-route relationships automatically.  
* **Multi-Model Workload Delegation:**  
* **Synthesis LLM (`gemma4`):** Generates clear, streaming chat responses.  
* **Knowledge Graph LLM (`llama3.1`):** Formats raw text into `(Entity)-[RELATION]->(Entity)` structures for Neo4j.  
* **Embedding Engine (`nomic-embed-text`):** Generates 768-dimensional dense vector embeddings.  
* **Memory & Attention Optimizations:** Leverages Flash Attention (`OLLAMA_FLASH_ATTENTION=1`) and 8-bit KV-cache quantization (`OLLAMA_KV_CACHE_TYPE=q8_0`) to halve VRAM overhead during long document evaluations.  
* **Multi-Interface Web Access:** Features an Open WebUI chat portal alongside a Streamlit document ingestion frontend.
---
## 🏛️ System Architecture Overview
```text  
+-----------------------+  
| Streamlit / OpenWebUI |  
+-----------+-----------+  
|  
v  
+---------------+---------------+  
|    FastAPI (LlamaIndex)       |  
+---------------+---------------+  
|  
+------------------------+---------------+---------------+------------------------+  
|                        |                               |                        |  
v                        v                               v                        v  
+----+------------+   +-------+---------+             +-------+---------+      +-------+---------+  
| MongoDB Docstore|   | Qdrant Vector   |             | Neo4j Knowledge |      | Ollama Local    |  
| (Parent Nodes   |   | Database (Leaf  |             | Graph DB (Graph |      | LLM Engine      |  
| Persistence)    |   | Embeddings)     |             | Triplets + APOC)|      | (Gemma4/Llama3) |  
+-----------------+   +-------+---------+             +-------+---------+      +-----------------+  
|                               |  
+---------------+---------------+  
|  
v  
+---------------+---------------+  
| QueryFusionRetriever (RRF)    |  
+---------------+---------------+  
|  
v  
+---------------+---------------+  
|     Gemma 4 Synthesis LLM     |  
+---------------+---------------+
💡 How LlamaIndex Orchestrates the Engine
1. Hierarchical Parent-Child Chunking & Docstore Persistence
Standard RAG pipelines struggle with chunk size trade-offs. This stack uses SentenceSplitter and a central document store:
> * **Leaf Nodes:** Embedded into Qdrant for granular similarity matching.  
> * **Parent Nodes:** Stored safely in **MongoDB** (graph\_rag\_db.docstore), allowing AutoMergingRetriever to reconstitute full parent context during queries even after system restarts.
2. Automated APOC Entity Deduplication
To prevent knowledge graph fragmentation caused by capitalization differences (e.g., "CyberAttack" vs "cyberattack"), the ingestion pipeline automatically triggers a Neo4j APOC procedure post-extraction:
Cypher  
MATCH (e:Entity)  
WITH toLower(e.id) AS canonical_name, collect(e) AS nodes  
WHERE size(nodes) > 1  
CALL apoc.refactor.mergeNodes(nodes, {properties: 'combine', mergeRels: true})  
YIELD node  
RETURN count(node);
3. Multi-Model Delegation Matrix
Pipeline Component	Dedicated Model	Rationale
Vector Embedding	nomic-embed-text	High-accuracy 768-dim dense semantic representation.
Graph Triplet Extraction	llama3.1	Formats facts into (Subject)-[Predicate]->(Object) graph structures.
Response Synthesis	gemma4	High-speed, high-reasoning chat completion.
📂 Project Directory Structure
Plaintext  
graphrag-stack/  
├── docker-compose.yml        # Orchestrates Ollama, Qdrant, Neo4j, MongoDB, Backend, Open WebUI, Streamlit  
├── README.md                 # Project documentation  
├── data/                     # Local document workspace for PDF, JSON, and CSV files  
├── backend/  
│   ├── Dockerfile            # Python 3.11 FastAPI image definition  
│   ├── main.py               # LlamaIndex pipeline, RRF, MongoDB docstore, & APOC deduplication  
│   └── requirements.txt      # Backend Python dependencies  
└── frontend/  
├── Dockerfile            # Streamlit portal image definition  
├── app.py                # File upload GUI  
└── requirements.txt      # Streamlit dependencies
🛠️ Prerequisites
> * **Docker** (v24.0+) & **Docker Compose** (v2.20+)  
> * **NVIDIA GPU** with CUDA support and nvidia-container-toolkit installed (Recommended: 12GB+ VRAM)
🚀 Installation & Setup Steps
1. Clone the Repository & Configure Workspace
Bash  
git clone [https://github.com/your-org/graphrag-stack.git](https://github.com/your-org/graphrag-stack.git)  
cd graphrag-stack  
mkdir -p data
2. Launch the Stack via Docker Compose
Build and start all container services in detached mode:
Bash  
docker compose up -d --build
3. Download Required Ollama Models
Download the execution models into the running ollama-engine container:
Bash  
docker exec -it ollama-engine ollama pull gemma4  
docker exec -it ollama-engine ollama pull llama3.1  
docker exec -it ollama-engine ollama pull nomic-embed-text
💻 Usage Guide
Service Endpoints
Service / Interface	URL	Description
Open WebUI	http://localhost:3000	ChatGPT-style interactive chat UI connected to backend.
Streamlit UI	http://localhost:8501	Drag-and-drop document upload and background ingestion portal.
FastAPI Backend	http://localhost:8000	REST API (OpenAI-compatible /v1/chat/completions endpoint).
Qdrant Dashboard	http://localhost:6333/dashboard	Visual collection inspector for dense vectors.
Neo4j Web Browser	http://localhost:7474	Graph visualizer (Default Auth: neo4j / password123).
Document Ingestion Flow
> 1. Access **Streamlit UI** at http://localhost:8501.  
> 2. Upload documents (.pdf, .docx, .json, .csv, .txt).  
> 3. Asynchronous background processing executes:  
Stage 1: Parent nodes saved to MongoDB docstore.
Stage 2: Leaf nodes embedded into Qdrant using nomic-embed-text.
Stage 3: Knowledge graph triplets extracted into Neo4j using llama3.1.
Stage 4: APOC routine executes entity merging and deduplication.
⚡ Performance Optimizations & Configuration
Ollama Docker Environment Settings (docker-compose.yml)
YAML  
ollama:  
image: ollama/ollama:latest  
environment:  
- OLLAMA_FLASH_ATTENTION=1       # Tiled CUDA attention kernels for fast linear scaling  
- OLLAMA_KV_CACHE_TYPE=q8_0      # 8-bit KV-cache quantization (50% VRAM savings)  
- OLLAMA_MAX_LOADED_MODELS=2     # Keeps gemma4 & llama3.1 concurrently in VRAM  
- OLLAMA_NUM_PARALLEL=2          # Prevents thread-locking during background ingestion  
- OLLAMA_KEEP_ALIVE=-1           # Pins models in VRAM indefinitely
🐛 Common Troubleshooting
Issue	Cause	Solution
ValueError: doc_id X not found	Missing parent nodes in docstore	Ensure MongoDB container is running and docstore URI is configured correctly in backend/main.py.
llama-server terminated / signal: killed	Out of Memory (OOM)	Ensure OLLAMA_KV_CACHE_TYPE=q8_0 is active or lower num_ctx.
input (X tokens) is too large	Single chunk exceeds physical batch size	Increase num_batch to 4096 in backend/main.py.
ReadTimeout: timed out	Request execution time exceeded default limit	Increase request_timeout=300.0 on Ollama objects.
