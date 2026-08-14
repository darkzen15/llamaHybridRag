Markdown  
# 🚀 Hybrid GraphRAG Stack: Multi-Model Local RAG Engine
A production-grade, local **Retrieval-Augmented Generation (RAG)** system that combines dense vector similarity search with structured knowledge graph retrieval. Built with **LlamaIndex**, **Ollama**, **Qdrant**, and **Neo4j**, this pipeline is optimized for high performance, memory efficiency, and handling massive, complex PDF documents locally without context window overflows or request timeouts.
---
## 📌 Features
* **Hybrid Reciprocal Rank Fusion (RRF):** Queries vector embeddings and knowledge graph structures in parallel, merging and re-ranking results to capture both semantic similarity and explicit entity relationships.  
* **Hierarchical Parent-Child Chunking:** Automatically splits documents into small leaf nodes (128 tokens) for precise vector matching while dynamically reconstructing larger parent nodes (2048 tokens) for rich LLM context synthesis.  
* **Multi-Model Workload Delegation:**  
* **Synthesis LLM (`gemma4`):** Generates clear, streaming chat responses.  
* **Knowledge Graph LLM (`llama3.1`):** Formats raw text into `(Entity)-[RELATION]->(Entity)` structures for Neo4j.  
* **Embedding Engine (`nomic-embed-text`):** Generates 768-dimensional dense vector embeddings.  
* **Memory & Attention Optimizations:** Leverages Flash Attention (`OLLAMA_FLASH_ATTENTION=1`) and 8-bit KV-cache quantization (`OLLAMA_KV_CACHE_TYPE=q8_0`) to halve VRAM overhead during long document context evaluations.  
* **Air-Gapped / Offline Deployment Ready:** Built to support offline environments using bundled wheel archives, pre-baked Docker images, and exported model weight volumes.  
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
+------------------------+------------------------+  
|                                                 |  
v                                                 v  
+-----------------+-----------------+             +-----------------+-----------------+  
|    Qdrant Vector Database         |             |   Neo4j Knowledge Graph Database  |  
| (Dense Embeddings - nomic-embed)  |             |  (Entity Triplets - llama3.1)   |  
+-----------------+-----------------+             +-----------------+-----------------+  
|                                                 |  
+------------------------+------------------------+  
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
LlamaIndex serves as the core framework connecting data pipelines to storage and model backends:
1. Hierarchical Parent-Child Chunking Logic
Python  
hierarchical_parser = HierarchicalNodeParser.from_defaults(  
chunk_sizes=[2048, 512, 128]  # Parent (2048) -> Middle (512) -> Child/Leaf (128)  
)
> * **Leaf Nodes (128 tokens):** Embedded into Qdrant for granular similarity matching.  
> * **Parent Nodes (2048 tokens):** Reconstructed dynamically by AutoMergingRetriever when sufficient leaf hits are retrieved, delivering complete context to the LLM.
2. Multi-Model Delegation Matrix
Pipeline Component	Dedicated Model	Rationale
Vector Embedding	nomic-embed-text	High-accuracy 768-dim dense semantic representation.
Graph Triplet Extraction	llama3.1	Formats facts into (Subject)-[Predicate]->(Object) graph structures.
Response Synthesis	gemma4	High-speed, high-reasoning chat completion.
3. Reciprocal Rank Fusion (RRF)
Combines vector hits (Qdrant) and structural relationship paths (Neo4j) into a unified, scored rank context using:
$$RRF\_Score(d \in D) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
📂 Project Directory Structure
Plaintext  
graphrag-stack/  
├── docker-compose.yml        # Orchestrates Ollama, Qdrant, Neo4j, Backend, Open WebUI, Streamlit  
├── README.md                 # Project documentation  
├── data/                     # Local document workspace for PDF, JSON, and CSV files  
├── backend/  
│   ├── Dockerfile            # Python 3.11 FastAPI image definition  
│   ├── main.py               # LlamaIndex pipeline, RRF, & FastAPI API routes  
│   └── requirements.txt      # Backend Python dependencies (LlamaIndex, PyPDF, etc.)  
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
3. Pull Required Ollama Models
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
> 3. Asynchronous processing runs in two stages:  
Stage 1 (Vector Indexing): Leaf nodes embedded into Qdrant using nomic-embed-text.
Stage 2 (Graph Extraction): Parent nodes processed by llama3.1 to write triplets into Neo4j.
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
Batch & Physical Window Safety (backend/main.py)
To prevent input (X tokens) is too large to process crashes during processing:
Python  
chat_llm = Ollama(  
model="gemma4",  
base_url=OLLAMA_HOST,  
request_timeout=300.0,  
additional_kwargs={  
"num_ctx": 16384,     # Extended context window for large syntheses  
"num_batch": 4096,    # Physical evaluation batch size >= max chunk size  
},  
)
🛠️ Air-Gapped / Offline Deployment Strategy
For isolated environments without internet connectivity:
> 1. **Python Wheels:** Pre-download dependencies:  
>    Bash  
>    pip download \-r requirements.txt \-d ./wheels
>    Install offline inside Dockerfile using:  
>    Dockerfile  
>    RUN pip install \--no-index \--find-links=/app/wheels \-r requirements.txt
> 2. **Docker Container Export:** Export base images on an internet-connected machine:  
>    Bash  
>    docker save \-o stack\_images.tar qdrant/qdrant neo4j:5.20-community ollama/ollama ghcr.io/open-webui/open-webui:main
>    Load on target system:  
>    Bash  
>    docker load \-i stack\_images.tar
> 3. **Model Weights Transfer:** Export the populated ollama\_data volume directly to the offline host.
🐛 Common Troubleshooting
Issue	Cause	Solution
llama-server terminated / signal: killed	Out of Memory (OOM)	Ensure OLLAMA_KV_CACHE_TYPE=q8_0 is active or lower num_ctx.
input (X tokens) is too large	Single chunk exceeds physical batch size	Increase num_batch to 4096 in backend/main.py.
ReadTimeout: timed out	Request execution time exceeded default limit	Increase request_timeout=300.0 on Ollama objects.
llama-index-readers-file package not found	Missing file parser library	Add llama-index-readers-file & pypdf to backend/requirements.txt.
Data in Qdrant but missing in Neo4j	Delayed graph extraction or initialization bug	Verify KnowledgeGraphIndex.from_documents(...) is used explicitly.
