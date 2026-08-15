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
    PropertyGraphIndex,
    Document,
)
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.indices.property_graph import DynamicLLMPathExtractor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever, AutoMergingRetriever

from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance

from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from llama_index.storage.docstore.mongodb import MongoDocumentStore

app = FastAPI(title="LlamaIndex Multi-Model Hybrid Graph + Vector RAG Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # NOTE: allow_credentials=True + allow_origins=["*"] is an invalid combo
    # (browsers reject it). Flip to allow_credentials=True only if you also
    # move to an explicit origin list.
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

# Ingestion tuning. See the Ollama server itself too -- set OLLAMA_NUM_PARALLEL
# and OLLAMA_MAX_LOADED_MODELS on that container, or these client-side workers
# just queue behind each other.
ENABLE_KG_EXTRACTION = os.getenv("ENABLE_KG_EXTRACTION", "true").lower() == "true"
KG_NUM_WORKERS = int(os.getenv("KG_NUM_WORKERS", "4"))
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
    embed_batch_size=EMBED_BATCH_SIZE,
    ollama_additional_kwargs={"num_ctx": 8192, "num_batch": 4096},
)

Settings.llm = chat_llm
Settings.embed_model = embed_model

# --- Hierarchical Node Parser Setup ---
# Level 1 (Parents): 2048 tokens | Level 2 (Middle): 512 tokens | Level 3 (Children/Leaves): 128 tokens
# Tune these if leaf-node volume is still too high for your ingestion budget --
# larger leaves = fewer embedding/extraction calls at the cost of retrieval granularity.
hierarchical_parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[2048, 512, 128]
)


def get_root_nodes_safe(all_nodes):
    """Return only the top-level (root) nodes from a hierarchical parse.

    We only want to run KG extraction once per "topic area", not once per
    parent AND once per middle-level chunk -- extracting from every non-leaf
    node multiplies LLM calls 4-5x for no real benefit.
    """
    try:
        from llama_index.core.node_parser import get_root_nodes
        return get_root_nodes(all_nodes)
    except ImportError:
        return [n for n in all_nodes if n.parent_node is None]


def get_storage_context():
    """Initializes and returns StorageContext connected to Qdrant, Neo4j & Mongo.

    (Previously this was defined twice -- the second definition silently
    shadowed the first, so the Qdrant collection-creation/dimension-check
    logic below never actually ran. Merged into one function.)
    """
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

    # 3. Graph Retriever (Neo4j) -- attach to the existing property graph without
    # re-running extraction (mirrors the original empty-documents trick).
    # NOTE: as_retriever() kwargs vary a bit across llama-index versions --
    # double check these against whatever version you have pinned.
    pg_index = PropertyGraphIndex(
        nodes=[],
        property_graph_store=storage_context.graph_store,
        embed_kg_nodes=False,
    )
    kg_retriever = pg_index.as_retriever(similarity_top_k=5)

    # 4. Hybrid Reciprocal Rank Fusion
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


def load_incident_records(file_path: str) -> List[Document]:
    """Parses a JSON array of flat records into one clean Document per record.
    Dynamically converts all fields into text for open-ended KG extraction.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    documents = []
    for r in records:
        text_lines = []
        
        # Dynamically read every field in the JSON record
        for key, value in r.items():
            # Flatten lists (like sources or tags) into a comma-separated string
            if isinstance(value, list):
                value = ", ".join(str(v) for v in value)
            
            # Capitalize the JSON key to make it read naturally like a document
            text_lines.append(f"{key.capitalize()}: {value}")
        
        text = "\n".join(text_lines)
        
        documents.append(
            Document(text=text, metadata={"guid": r.get("guid"), "year": r.get("year")})
        )
    return documents


def process_file_background(file_path: str):
    """Processes large files with hierarchical parent-child chunking.

    Order matters here: leaf embedding happens first so the file becomes
    searchable as soon as possible, and the (much slower) KG extraction runs
    after, restricted to root-level chunks only, and can be disabled entirely
    via ENABLE_KG_EXTRACTION for fast iteration.
    """
    t_start = time.time()
    try:
        if file_path.endswith(".json"):
            documents = load_incident_records(file_path)
        else:
            reader = SimpleDirectoryReader(input_files=[file_path])
            documents = reader.load_data()

        if not documents:
            print(f"Warning: No valid text content found in {file_path}")
            return
        print(f"[{file_path}] loaded {len(documents)} document(s) in {time.time() - t_start:.1f}s")

        storage_context = get_storage_context()

        # Step A: Parse documents into complete parent/child node hierarchy
        t0 = time.time()
        all_nodes = hierarchical_parser.get_nodes_from_documents(documents)
        leaf_nodes = get_leaf_nodes(all_nodes)
        print(
            f"[{file_path}] parsed {len(all_nodes)} nodes "
            f"({len(leaf_nodes)} leaves) in {time.time() - t0:.1f}s"
        )

        # Step B: Save parent/child mapping metadata to Docstore so AutoMergingRetriever can look up parent nodes
        t0 = time.time()
        storage_context.docstore.add_documents(all_nodes)
        print(f"[{file_path}] docstore write in {time.time() - t0:.1f}s")

        # Step C: Index ONLY leaf nodes into Qdrant (keeps vector search precise
        # and lets search go live before KG extraction finishes).
        t0 = time.time()
        VectorStoreIndex(leaf_nodes, storage_context=storage_context)
        print(f"[{file_path}] embedded {len(leaf_nodes)} leaf nodes in {time.time() - t0:.1f}s")

        if not ENABLE_KG_EXTRACTION:
            print(f"[{file_path}] KG extraction disabled, skipping")
            return

        # Step D: Extract triplets from ROOT nodes only (not every parent AND
        # middle-level node -- that was multiplying LLM calls 4-5x for no
        # benefit). Uses ID-set membership instead of `node not in list`,
        # which was an accidental O(n^2) scan over every node.
        t0 = time.time()
        root_nodes = get_root_nodes_safe(all_nodes)
        print(f"[{file_path}] {len(root_nodes)} root nodes selected for KG extraction")

        # Replace SimpleLLMPathExtractor with DynamicLLMPathExtractor
        kg_extractor = DynamicLLMPathExtractor(
            llm=kg_llm,
            num_workers=KG_NUM_WORKERS,
            max_triplets_per_chunk=15, # Increased to allow a broader graph
        )
        
        PropertyGraphIndex(
            nodes=root_nodes,
            kg_extractors=[kg_extractor],
            property_graph_store=storage_context.graph_store,
            embed_kg_nodes=False,
            show_progress=True,
        )
        print(f"[{file_path}] KG extraction in {time.time() - t0:.1f}s")

        print(f"[{file_path}] total ingestion time {time.time() - t_start:.1f}s")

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
        try:
            # Run the blocking query call in a worker thread so it doesn't
            # freeze the event loop for other concurrent requests.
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