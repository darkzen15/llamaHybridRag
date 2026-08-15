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
from typing import Literal

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    PropertyGraphIndex,
    Document,
)
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever, AutoMergingRetriever

from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance

from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.storage.docstore.mongodb import MongoDocumentStore
from llama_index.core.indices.property_graph import SchemaLLMPathExtractor

app = FastAPI(title="Hybrid Graph + Vector RAG Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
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

ENABLE_KG_EXTRACTION = os.getenv("ENABLE_KG_EXTRACTION", "true").lower() == "true"
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "20"))

query_engine = None

# --- LLM and Embedding Configuration ---

# 1. Synthesis LLM (Gemma 4)
chat_llm = Ollama(
    model="gemma4:12b",
    base_url=OLLAMA_HOST,
    request_timeout=300.0,
    additional_kwargs={"num_ctx": 16384, "num_batch": 4096},
)

# 2. Dedicated Graph Extraction LLM (Qwen 3 14B)
kg_extraction_llm = Ollama(
    model="qwen3:14b",
    base_url=OLLAMA_HOST,
    request_timeout=300.0,
    json_mode=True,
    additional_kwargs={"num_ctx": 8192, "num_batch": 4096, "think": False},
)

# 3. Embedding Model (Nomic Embed)
embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url=OLLAMA_HOST,
    embed_batch_size=EMBED_BATCH_SIZE,
    ollama_additional_kwargs={"num_ctx": 8192, "num_batch": 4096},
)

Settings.llm = chat_llm
Settings.embed_model = embed_model

# --- Schema-Guided LLM Extractor for Unstructured Files ---
allowed_entities = Literal["PERSON", "ORGANIZATION", "TECHNOLOGY", "LOCATION", "EVENT", "DOCUMENT"]
allowed_relations = Literal["TARGETED", "DEVELOPED", "LOCATED_IN", "PART_OF", "MENTIONS"]

schema_kg_extractor = SchemaLLMPathExtractor(
    llm=kg_extraction_llm,
    possible_entities=allowed_entities,
    possible_relations=allowed_relations,
    strict=True,
)

# --- Hierarchical Node Parser ---
hierarchical_parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[8192, 2048, 512]
)


def get_root_nodes_safe(all_nodes):
    """Return only top-level (root) nodes from hierarchical parse."""
    try:
        from llama_index.core.node_parser import get_root_nodes
        return get_root_nodes(all_nodes)
    except ImportError:
        return [n for n in all_nodes if n.parent_node is None]


def get_storage_context():
    """Initializes standard connections to Qdrant, Neo4j, and MongoDB."""
    qdrant_client = QdrantClient(url=QDRANT_URL)
    collection_name = "graph_rag_vectors"

    if qdrant_client.collection_exists(collection_name):
        info = qdrant_client.get_collection(collection_name)
        if info.config.params.vectors.size != 768:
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
    graph_store = Neo4jPropertyGraphStore(
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        url=NEO4J_URL,
    )
    docstore = MongoDocumentStore.from_uri(
        uri=MONGO_URI,
        db_name="graph_rag_db",
        namespace="docstore",
    )

    return StorageContext.from_defaults(
        vector_store=vector_store,
        graph_store=graph_store,
        docstore=docstore,
    )


def build_query_engine():
    """Builds query engine querying both Qdrant vectors and Neo4j graph nodes."""
    storage_context = get_storage_context()

    # 1. Vector Retriever
    vector_store = storage_context.vector_store
    vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    base_vector_retriever = vector_index.as_retriever(similarity_top_k=12)

    auto_merging_vector_retriever = AutoMergingRetriever(
        vector_retriever=base_vector_retriever,
        storage_context=storage_context,
        simple_ratio_thresh=0.5,
    )

    # 2. Graph Retriever
    pg_index = PropertyGraphIndex(
        nodes=[],
        property_graph_store=storage_context.graph_store,
        embed_kg_nodes=False,
    )
    kg_retriever = pg_index.as_retriever(similarity_top_k=5)

    # 3. Hybrid Fusion
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[auto_merging_vector_retriever, kg_retriever],
        similarity_top_k=5,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=True,
    )

    return RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        llm=chat_llm,
    )


def initialize_rag():
    global query_engine
    query_engine = build_query_engine()


def load_json_records_stream(file_path: str) -> List[Document]:
    """Safely loads massive STIX or JSON files using standard UTF-8 text parsing."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "objects" in data:
        records = data["objects"]
    elif isinstance(data, list):
        records = data
    else:
        records = [data]

    documents = []
    for r in records:
        if not isinstance(r, dict):
            continue

        text_lines = []
        for key, value in r.items():
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value)
            elif isinstance(value, dict):
                value = json.dumps(value)
            text_lines.append(f"{key.capitalize()}: {value}")

        text = "\n".join(text_lines)

        documents.append(
            Document(
                text=text,
                metadata={
                    "guid": r.get("id") or r.get("guid"),
                    "name": r.get("name"),
                    "type": r.get("type"),
                    "raw_json": r,
                },
            )
        )
    return documents


def ingest_json_batched_to_neo4j(documents: List[Document], graph_store: Neo4jPropertyGraphStore):
    """Robust, high-performance batched Cypher ingestion using standard labels and properties."""
    driver = graph_store._driver
    
    batches = {}
    for doc in documents:
        record = doc.metadata.get("raw_json", {})
        if not record:
            continue
        node_type = record.get("type", "incident")
        if node_type not in batches:
            batches[node_type] = []
        batches[node_type].append(record)

    with driver.session() as session:
        for node_type, records in batches.items():
            payload = []
            for r in records:
                name = str(r.get("name") or r.get("id") or r.get("guid") or "Unknown")
                
                for k, v in r.items():
                    if k in ["name", "id", "guid", "type"] or not v:
                        continue
                    
                    relation_type = f"HAS_{k.upper().replace(' ', '_')}"
                    items = v if isinstance(v, list) else [v]
                    
                    for item in items:
                        if item:
                            item_str = str(item)[:300]
                            payload.append({
                                "main_name": name,
                                "node_type": node_type,
                                "rel_type": relation_type,
                                "prop_key": k,
                                "prop_val": item_str
                            })

            chunk_size = 500
            for i in range(0, len(payload), chunk_size):
                chunk = payload[i:i + chunk_size]
                query = (
                    "UNWIND $batch as row "
                    "MERGE (i:Entity {name: row.main_name, type: row.node_type}) "
                    "MERGE (p:Property {value: row.prop_val, key: row.prop_key}) "
                    "MERGE (i)-[r:RELATED_TO {type: row.rel_type}]->(p)"
                )
                session.run(query, batch=chunk)


def process_file_background(file_path: str):
    t_start = time.time()
    try:
        is_json = file_path.endswith(".json")
        if is_json:
            documents = load_json_records_stream(file_path)
        else:
            reader = SimpleDirectoryReader(input_files=[file_path])
            documents = reader.load_data()

        if not documents:
            print(f"Warning: No valid text content found in {file_path}")
            return
        print(f"[{file_path}] loaded {len(documents)} document(s) in {time.time() - t_start:.1f}s")

        storage_context = get_storage_context()
        t0 = time.time()

        if is_json:
            leaf_nodes = documents
            print(f"[{file_path}] Bypassed text chunking for JSON bundle: {len(leaf_nodes)} nodes ready.")
        else:
            all_nodes = hierarchical_parser.get_nodes_from_documents(documents)
            leaf_nodes = get_leaf_nodes(all_nodes)
            for i in range(0, len(all_nodes), 1000):
                storage_context.docstore.add_documents(all_nodes[i:i + 1000])

        print(f"[{file_path}] Node preparation complete in {time.time() - t0:.1f}s")

        # Step C: Qdrant Vector embedding (batched in chunks of 500)
        t0 = time.time()
        vector_index = VectorStoreIndex.from_vector_store(
            vector_store=storage_context.vector_store,
            storage_context=storage_context,
        )
        for i in range(0, len(leaf_nodes), 500):
            vector_index.insert_nodes(leaf_nodes[i:i + 500])
        print(f"[{file_path}] embedded {len(leaf_nodes)} nodes into Qdrant in {time.time() - t0:.1f}s")

        # Step D: Knowledge Graph Ingestion
        if ENABLE_KG_EXTRACTION:
            t0 = time.time()
            if is_json:
                ingest_json_batched_to_neo4j(documents, storage_context.graph_store)
                print(f"[{file_path}] Batched Neo4j JSON Graph built in {time.time() - t0:.1f}s")
            else:
                root_nodes = get_root_nodes_safe(all_nodes)
                PropertyGraphIndex(
                    nodes=root_nodes,
                    kg_extractors=[schema_kg_extractor],
                    property_graph_store=storage_context.graph_store,
                    embed_kg_nodes=False,
                    show_progress=True,
                )
                print(f"[{file_path}] Schema-Guided LLM Graph built in {time.time() - t0:.1f}s")

        print(f"[{file_path}] total ingestion time {time.time() - t_start:.1f}s")
        initialize_rag()

    except Exception as e:
        print(f"CRITICAL BACKGROUND ERROR on {file_path}: {e}")
        import traceback
        traceback.print_exc()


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
        "message": f"File '{file.filename}' uploaded. Streaming hybrid ingestion active into Qdrant & Neo4j.",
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
        try:
            response = await query_engine.aquery(user_query)
            full_text = str(response)
        except Exception as e:
            error_payload = {
                "id": "chatcmpl-graphrag",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": request.model,
                "choices": [{"index": 0, "delta": {"content": f"[error] {e}"}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(error_payload)}\n\n"
            yield "data: [DONE]\n\n"
            return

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