# 🚀 GraphRAG: Multi-Model Hybrid Graph + Vector RAG Pipeline

A production-grade, local **Retrieval-Augmented Generation (RAG)** pipeline powered by **LlamaIndex**, **Ollama**, **Qdrant**, and **Neo4j**. 

This system merges traditional vector-similarity search with structured knowledge graph retrieval. It features an optimized execution stack capable of processing massive PDF documents locally without memory overflows, context crashes, or request timeouts.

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