import os
import time
import json
import shutil
import asyncio
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    KnowledgeGraphIndex,
)
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.readers.json import JSONReader
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever, AutoMergingRetriever

from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jGraphStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance

from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from llama_index.core import StorageContext
from llama_index.storage.docstore.mongodb import MongoDocumentStore

app = FastAPI(title="LlamaIndex Multi-Model Hybrid Graph + Vector RAG Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Environment Variables ---
NEO4J_URL = os.getenv("NEO4J_URL", "bolt://neo4j:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password123")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://ollama:11434")
MONGO_URI = os.getenv("MONGO_URI", "mongodb://root:password123@mongodb:27017")
query_engine = None

# --- LLM and Embedding Configuration ---

# 1. Synthesis LLM (Gemma 4)
chat_llm = Ollama(
    model="gemma4",
    base_url=OLLAMA_HOST,
    request_timeout=300.0,
    additional_kwargs={"num_ctx": 16384, "num_batch": 4096},
)

# 2. Graph Triplet Extraction LLM (Llama 3.1)
kg_llm = Ollama(
    model="llama3.1",
    base_url=OLLAMA_HOST,
    request_timeout=300.0,
    additional_kwargs={"num_ctx": 8192, "num_batch": 4096},
)

# 3. Embedding Model (Nomic Embed)
embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url=OLLAMA_HOST,
    ollama_additional_kwargs={"num_ctx": 8192, "num_batch": 4096},
)

Settings.llm = chat_llm
Settings.embed_model = embed_model

# --- Hierarchical Node Parser Setup ---
# Level 1 (Parents): 2048 tokens | Level 2 (Middle): 512 tokens | Level 3 (Children/Leaves): 128 tokens
hierarchical_parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[2048, 512, 128]
)


def get_storage_context():
    """Initializes and returns StorageContext connected to Qdrant & Neo4j."""
    qdrant_client = QdrantClient(url=QDRANT_URL)
    collection_name = "graph_rag_vectors"

    if qdrant_client.collection_exists(collection_name):
        info = qdrant_client.get_collection(collection_name)
        current_dim = info.config.params.vectors.size

        if current_dim != 768:
            print(f"Recreating Qdrant collection: switching vector size from {current_dim} to 768")
            qdrant_client.recreate_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )
    else:
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )

    vector_store = QdrantVectorStore(client=qdrant_client, collection_name=collection_name)
    graph_store = Neo4jGraphStore(
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        url=NEO4J_URL,
        database="neo4j",
    )
    return StorageContext.from_defaults(
        vector_store=vector_store, graph_store=graph_store
    )


def build_query_engine():
    """Builds the hybrid query engine using AutoMergingRetriever to consolidate child chunks into parents."""
    storage_context = get_storage_context()

    # 1. Base Vector Index
    vector_store = storage_context.vector_store
    vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    base_vector_retriever = vector_index.as_retriever(similarity_top_k=12)

    # 2. AutoMergingRetriever: Automatically reconstructs parent nodes if >= 50% of child chunks are retrieved
    auto_merging_vector_retriever = AutoMergingRetriever(
        vector_retriever=base_vector_retriever,
        storage_context=storage_context,
        simple_ratio_thresh=0.5,
    )

    # 3. Knowledge Graph Retriever (Neo4j)
    kg_index = KnowledgeGraphIndex.from_documents([], storage_context=storage_context)
    kg_retriever = kg_index.as_retriever(retriever_mode="hybrid", similarity_top_k=5)

    # 4. Hybrid Reciprocal Rank Fusion
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[auto_merging_vector_retriever, kg_retriever],
        similarity_top_k=5,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )

    return RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        llm=chat_llm,
    )


def initialize_rag():
    global query_engine
    query_engine = build_query_engine()


def get_storage_context():
    qdrant_client = QdrantClient(url=QDRANT_URL)
    vector_store = QdrantVectorStore(client=qdrant_client, collection_name="graph_rag_vectors")
    graph_store = Neo4jGraphStore(username=NEO4J_USER, password=NEO4J_PASSWORD, url=NEO4J_URL)

    # Mongo Document Store
    docstore = MongoDocumentStore.from_uri(
        uri=MONGO_URI,
        db_name="graph_rag_db",
        namespace="docstore"
    )

    return StorageContext.from_defaults(
        vector_store=vector_store,
        graph_store=graph_store,
        docstore=docstore,
    )


def process_file_background(file_path: str):
    """Processes large PDFs with Hierarchical Parent-Child Chunking."""
    try:
        if file_path.endswith(".json"):
            json_reader = JSONReader(clean_json=True)
            documents = json_reader.load_data(input_file=file_path)
        else:
            reader = SimpleDirectoryReader(input_files=[file_path])
            documents = reader.load_data()

        if not documents:
            print(f"Warning: No valid text content found in {file_path}")
            return

        storage_context = get_storage_context()

        # Step A: Parse documents into complete parent/child node hierarchy
        all_nodes = hierarchical_parser.get_nodes_from_documents(documents)

        # Step B: Extract only LEAF nodes (128-token chunks) for Qdrant vector indexing
        leaf_nodes = get_leaf_nodes(all_nodes)

        # Step C: Save parent/child mapping metadata to Docstore so AutoMergingRetriever can look up parent nodes
        storage_context.docstore.add_documents(all_nodes)

        # 1. Index ONLY leaf nodes into Qdrant (keeps vector search precise)
        VectorStoreIndex(leaf_nodes, storage_context=storage_context)

        # 2. Extract triplets into Neo4j from parent nodes for broader context extraction
        parent_nodes = [node for node in all_nodes if node not in leaf_nodes]
        KnowledgeGraphIndex(
            parent_nodes if parent_nodes else leaf_nodes,
            storage_context=storage_context,
            llm=kg_llm,
            max_triplets_per_chunk=3,
            include_embeddings=True,
        )

        print(f"Successfully processed and hierarchically indexed: {file_path}")

    except Exception as e:
        print(f"Error processing background ingestion for {file_path}: {e}")


@app.on_event("startup")
def startup_event():
    time.sleep(5)
    try:
        initialize_rag()
    except Exception as e:
        print(f"Initialization waiting for databases or models: {e}")


@app.post("/v1/files/ingest")
async def ingest_file(file: UploadFile = File(...)):
    os.makedirs("./data", exist_ok=True)
    file_path = os.path.join("./data", file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    asyncio.create_task(asyncio.to_thread(process_file_background, file_path))

    return {
        "status": "processing",
        "message": f"File '{file.filename}' uploaded. Hierarchical chunking active into Qdrant & Neo4j.",
    }


# --- OpenAI API Schemas & Chat Endpoints ---
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "graph-rag-gemma4"
    messages: List[ChatMessage]
    stream: Optional[bool] = True


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "graph-rag-gemma4",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "llamaindex",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    global query_engine
    if not query_engine:
        raise HTTPException(status_code=503, detail="RAG Engine initializing, try again shortly...")

    user_query = request.messages[-1].content

    async def event_generator():
        response = query_engine.query(user_query)
        full_text = str(response)

        for chunk in full_text.split(" "):
            payload = {
                "id": "chatcmpl-graphrag",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request.model,
                "choices": [{"index": 0, "delta": {"content": chunk + " "}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(payload)}\n\n"

        end_payload = {
            "id": "chatcmpl-graphrag",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": request.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(end_payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")