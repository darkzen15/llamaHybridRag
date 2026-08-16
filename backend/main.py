import os
import re
import time
import json
import shutil
import asyncio
import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.http.models import VectorParams, Distance

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    Document,
    PromptTemplate
)
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.indices.property_graph import CustomPGRetriever, CUSTOM_RETRIEVE_TYPE, PGRetriever

from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.graph_stores.neo4j import Neo4jPropertyGraphStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.storage.docstore.mongodb import MongoDocumentStore

# --- Native Neo4j GraphRAG Imports for PDF/Unstructured Pipeline ---
from neo4j_graphrag.llm import OllamaLLM
from neo4j_graphrag.embeddings import OllamaEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline

# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("RAG_Ingestion")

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

FULLTEXT_INDEX_NAME = "entity_property_fts"
QDRANT_COLLECTION_NAME = "graph_rag_vectors"
QDRANT_VECTOR_SIZE = 768

query_engine = None

# Cached connections, built once and reused for the app's lifetime instead of
# reconnecting on every call to get_storage_context() (which previously
# happened after every single file ingest via initialize_rag()). Reusing a
# single client/driver instance is also the documented best practice for
# qdrant-client, the neo4j driver, and pymongo.
_neo4j_graph_store: Optional[Neo4jPropertyGraphStore] = None
_storage_context: Optional[StorageContext] = None

# --- LLM and Embedding Configuration ---

DEFAULT_CHAT_MODEL = "qwen2.5:14b"
DEFAULT_TEMPERATURE = 0.8

# Models allowed to be selected dynamically via the OpenAI-style `model`
# field in a chat request. Kept as an explicit whitelist so an OpenWebUI
# user can't point this server at an arbitrary Ollama model name (typos,
# unpulled models, or something never intended to be exposed here).
ALLOWED_CHAT_MODELS = {
    "qwen2.5:14b",
    "qwen2.5:7b",
    "llama3.1:8b",
    "mistral-nemo:12b",
}

# 1. Synthesis LLM (Qwen 14B) - default/startup instance
chat_llm = Ollama(
    model=DEFAULT_CHAT_MODEL,
    base_url=OLLAMA_HOST,
    request_timeout=300.0,
    temperature=DEFAULT_TEMPERATURE,
    additional_kwargs={
        "num_ctx": 8192,
        "num_batch": 2048,
        "top_p": 0.95,
        "system": "You are a helpful, brilliant, and expressive AI engineering collaborator. Provide thorough, detailed, and conversational answers without being overly rigid or terse.",
    },
)

# Cache of Ollama LLM clients keyed by (model name, temperature), so we
# don't build a new client object on every single chat request. Cheap
# (no network I/O at construction time), but no reason to churn objects
# unnecessarily.
_llm_cache = {(DEFAULT_CHAT_MODEL, DEFAULT_TEMPERATURE): chat_llm}

def get_chat_llm(model_name: Optional[str], temperature: Optional[float] = None) -> Ollama:
    """Returns the (cached) Ollama LLM for the given model name and
    temperature, falling back to defaults for either if not given or out
    of range (model not in the allowed set — e.g. the placeholder
    'graph-rag-qwen' from /v1/models, or an OpenWebUI selection outside
    our whitelist; temperature outside Ollama's valid 0.0-2.0 range)."""
    if model_name not in ALLOWED_CHAT_MODELS:
        model_name = DEFAULT_CHAT_MODEL

    if temperature is None or not (0.0 <= temperature <= 2.0):
        temperature = DEFAULT_TEMPERATURE

    cache_key = (model_name, temperature)
    if cache_key not in _llm_cache:
        _llm_cache[cache_key] = Ollama(
            model=model_name,
            base_url=OLLAMA_HOST,
            request_timeout=300.0,
            temperature=temperature,
            additional_kwargs={
                "num_ctx": 8192,
                "num_batch": 2048,
                "top_p": 0.95,
                "system": "You are a helpful, brilliant, and expressive AI engineering collaborator. Provide thorough, detailed, and conversational answers without being overly rigid or terse.",
            },
        )
    return _llm_cache[model_name]

# 2. Embedding Model (Nomic Embed) for LlamaIndex/Qdrant
embed_model = OllamaEmbedding(
    model_name="nomic-embed-text",
    base_url=OLLAMA_HOST,
    embed_batch_size=EMBED_BATCH_SIZE,
    ollama_additional_kwargs={"num_ctx": 8192, "num_batch": 4096},
)

Settings.llm = chat_llm
Settings.embed_model = embed_model

# --- Schema Definition for Graph Extraction ---
node_labels = ["PERSON", "ORGANIZATION", "TECHNOLOGY", "LOCATION", "EVENT", "DOCUMENT"]
rel_types = ["TARGETED", "DEVELOPED", "LOCATED_IN", "PART_OF", "MENTIONS"]

# --- Hierarchical Node Parser ---
hierarchical_parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[8192, 2048, 512]
)

def _get_neo4j_graph_store() -> Neo4jPropertyGraphStore:
    """Returns the app's single cached Neo4j driver/graph-store, creating it on first use."""
    global _neo4j_graph_store
    if _neo4j_graph_store is None:
        _neo4j_graph_store = Neo4jPropertyGraphStore(
            username=NEO4J_USER,
            password=NEO4J_PASSWORD,
            url=NEO4J_URL,
        )
    return _neo4j_graph_store

def get_storage_context() -> StorageContext:
    """Returns the app's single cached StorageContext (Qdrant + Neo4j + MongoDB),
    building the underlying connections on first use."""
    global _storage_context
    if _storage_context is not None:
        return _storage_context

    qdrant_client = QdrantClient(url=QDRANT_URL)
    async_qdrant_client = AsyncQdrantClient(url=QDRANT_URL)

    if qdrant_client.collection_exists(QDRANT_COLLECTION_NAME):
        info = qdrant_client.get_collection(QDRANT_COLLECTION_NAME)
        if info.config.params.vectors.size != QDRANT_VECTOR_SIZE:
            qdrant_client.recreate_collection(
                collection_name=QDRANT_COLLECTION_NAME,
                vectors_config=VectorParams(size=QDRANT_VECTOR_SIZE, distance=Distance.COSINE),
            )
    else:
        qdrant_client.create_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(size=QDRANT_VECTOR_SIZE, distance=Distance.COSINE),
        )

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        aclient=async_qdrant_client,
        collection_name=QDRANT_COLLECTION_NAME,
    )

    docstore = MongoDocumentStore.from_uri(
        uri=MONGO_URI,
        db_name="graph_rag_db",
        namespace="docstore",
    )

    _storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        graph_store=_get_neo4j_graph_store(),
        docstore=docstore,
    )
    return _storage_context

# --- Fast, LLM-free retriever over the Entity/Property graph ---
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "what", "who", "which", "how", "does", "did", "do",
    "with", "that", "this", "it", "be", "has", "have", "had", "as", "by",
}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+")

class FastKeywordPGRetriever(CustomPGRetriever):
    def init(self, similarity_top_k: int = 2, **kwargs) -> None:
        self.similarity_top_k = similarity_top_k
        self._driver = self.graph_store._driver

    @staticmethod
    def _to_lucene_query(query_str: str) -> str:
        words = _TOKEN_RE.findall(query_str.lower())
        keywords = [w for w in words if w not in _STOPWORDS and len(w) > 2]
        if not keywords:
            return query_str
        return " OR ".join(keywords)

    _CYPHER = (
        f"CALL db.index.fulltext.queryNodes('{FULLTEXT_INDEX_NAME}', $q) "
        "YIELD node, score "
        "WITH node, score ORDER BY score DESC LIMIT $limit "
        "OPTIONAL MATCH (node)-[r]-(neighbor) "
        "RETURN node, score, "
        "collect({rel: type(r), name: neighbor.name, value: neighbor.value})[..5] AS edges"
    )

    def _run(self, query_str: str) -> List[NodeWithScore]:
        lucene_q = self._to_lucene_query(query_str)
        with self._driver.session() as session:
            rows = session.run(self._CYPHER, q=lucene_q, limit=self.similarity_top_k).data()

        results = []
        for row in rows:
            node = row["node"]
            label = node.get("name") or node.get("value") or "unknown"
            lines = [str(label)]
            for edge in row["edges"]:
                if edge["rel"] and (edge["name"] or edge["value"]):
                    lines.append(f"  -[{edge['rel']}]-> {edge['name'] or edge['value']}")
            results.append(
                NodeWithScore(node=TextNode(text="\n".join(lines)), score=row["score"])
            )
        return results

    def custom_retrieve(self, query_str: str) -> CUSTOM_RETRIEVE_TYPE:
        try:
            return self._run(query_str)
        except Exception as e:
            logger.error(f"FastKeywordPGRetriever error (returning no graph context): {e}")
            return []

    async def acustom_retrieve(self, query_str: str) -> CUSTOM_RETRIEVE_TYPE:
        return await asyncio.to_thread(self.custom_retrieve, query_str)

DEFAULT_SYSTEM_PROMPT = (
    "You are a cybersecurity expert and threat intelligence analyst."
)

_ID_SAFETY_INSTRUCTION = (
    "Answer in natural language only. Do not include record IDs, GUIDs, "
    "hashes, or other internal identifiers in your answer — refer to "
    "records by their name or type instead."
)

def _build_qa_prompt(system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> PromptTemplate:
    """Builds the RAG text_qa_template, embedding the given system/persona
    text (e.g. from an OpenWebUI request) into the instruction. The
    anti-ID-leak instruction is always appended regardless of what the
    caller supplies, so it can't be dropped by a custom system prompt."""
    return PromptTemplate(
        "Optional background context from database records:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        f"{system_prompt}\n"
        "Using this context when relevant, please answer the query thoroughly. \n"
       "Please add additional information you think is specifically relevant to this. \n"
       "Answer like you are a cybersecurity expert: {query_str}\n"
        f"{_ID_SAFETY_INSTRUCTION}\n"
        "Answer: "
    )

_hybrid_retriever: Optional[QueryFusionRetriever] = None

def get_hybrid_retriever() -> QueryFusionRetriever:
    """Returns the app's single cached hybrid (vector + graph) retriever,
    building it on first use. Cheap to reuse across requests since it just
    wraps already-open Qdrant/Neo4j connections."""
    global _hybrid_retriever
    if _hybrid_retriever is not None:
        return _hybrid_retriever

    storage_context = get_storage_context()

    vector_store = storage_context.vector_store
    vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    vector_retriever = vector_index.as_retriever(similarity_top_k=4)

    kg_retriever = PGRetriever(
        sub_retrievers=[
            FastKeywordPGRetriever(storage_context.graph_store, similarity_top_k=2)
        ]
    )

    _hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, kg_retriever],
        similarity_top_k=4,
        num_queries=1,
        mode="simple",
        use_async=True,
    )
    return _hybrid_retriever

def build_query_engine(
    llm: Optional[Ollama] = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> RetrieverQueryEngine:
    """Builds a query engine for one request (or startup) from the cached
    retriever, with the given LLM and system prompt. Cheap: no new network
    connections, just wires together already-built pieces."""
    return RetrieverQueryEngine.from_args(
        retriever=get_hybrid_retriever(),
        llm=llm or chat_llm,
        text_qa_template=_build_qa_prompt(system_prompt),
        streaming=True,
        use_async=True,
    )

def initialize_rag():
    """Startup/health-check hook: builds the retriever (and its underlying
    Qdrant/Neo4j/Mongo connections) once and confirms the default query
    engine can be constructed. Per-request engines in chat_completions()
    reuse the same cached retriever via build_query_engine()."""
    global query_engine
    query_engine = build_query_engine()

def load_json_records_stream(file_path: str) -> List[Document]:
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

        # id/guid/hash-style fields are kept in metadata (below) for lookups,
        # but excluded from the text body so they never end up inside
        # context_str and get echoed back by the LLM.
        _ID_LIKE_KEYS = {"id", "guid", "hash", "sha1", "sha256", "md5", "uuid"}

        text_lines = []
        for key, value in r.items():
            if key.lower() in _ID_LIKE_KEYS:
                continue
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

_REL_TYPE_SAFE_RE = re.compile(r"[^A-Z0-9_]")

def _sanitize_rel_type(key: str) -> str:
    rel = f"HAS_{key.upper().replace(' ', '_')}"
    rel = _REL_TYPE_SAFE_RE.sub("_", rel).strip("_")
    if not rel or not rel[0].isalpha():
        rel = f"REL_{rel}" if rel else "REL_UNKNOWN"
    return rel[:100]

def ingest_json_batched_to_neo4j(documents: List[Document], graph_store: Neo4jPropertyGraphStore):
    logger.info("Starting JSON batch ingestion to Neo4j...")
    driver = graph_store._driver

    # Neo4j does not allow relationship types to be passed as query parameters
    # (":$(row.rel_type)" is not valid Cypher) - relationship types must be
    # literal identifiers in the query string. Since rel_type is already
    # sanitized to a safe [A-Z0-9_] identifier by _sanitize_rel_type, group
    # rows by rel_type up front so the type can be inlined per group's query
    # text below - built directly in one pass rather than a flat list that
    # then gets regrouped.
    by_rel_type = {}
    total_rows = 0
    for doc in documents:
        record = doc.metadata.get("raw_json", {})
        if not record:
            continue
        node_type = record.get("type", "incident")
        name = str(record.get("name") or record.get("id") or record.get("guid") or "Unknown")

        for k, v in record.items():
            if k in ("name", "id", "guid", "type") or not v:
                continue

            rel_type = _sanitize_rel_type(k)
            items = v if isinstance(v, list) else [v]

            for item in items:
                if item:
                    by_rel_type.setdefault(rel_type, []).append({
                        "main_name": name,
                        "node_type": node_type,
                        "rel_type": rel_type,
                        "prop_key": k,
                        "prop_val": str(item)[:300],
                    })
                    total_rows += 1

    chunk_size = 500
    total_chunks = sum(
        (len(rows) + chunk_size - 1) // chunk_size for rows in by_rel_type.values()
    )
    logger.info(
        f"Prepared {total_rows} relationships/properties across "
        f"{len(by_rel_type)} relationship types in {total_chunks} batches."
    )

    batch_num = 0
    with driver.session() as session:
        for rel_type, rows in by_rel_type.items():
            query = (
                "UNWIND $batch as row "
                "MERGE (i:Entity {name: row.main_name, type: row.node_type}) "
                "MERGE (p:Property {value: row.prop_val, key: row.prop_key}) "
                f"MERGE (i)-[r:{rel_type}]->(p)"
            )
            for i in range(0, len(rows), chunk_size):
                chunk = rows[i:i + chunk_size]
                session.run(query, batch=chunk)
                batch_num += 1
                logger.info(f"Neo4j Ingestion: Processed batch {batch_num}/{total_chunks} ({len(chunk)} records, type={rel_type})")

    logger.info("Finished batched Neo4j ingestion.")

def ingest_unstructured_via_neo4j_graphrag(file_path: str, graph_store: Neo4jPropertyGraphStore):
    logger.info(f"Ingesting unstructured text using native neo4j-graphrag SimpleKGPipeline...")

    # Instantiate native wrappers required by SimpleKGPipeline
    # NOTE: neo4j_graphrag's OllamaLLM/OllamaEmbeddings forward **kwargs
    # straight to the official `ollama` client, which expects `host=`, not
    # `base_url=` (that's a llama_index-specific kwarg). Passing base_url
    # here collides with the base_url ollama.Client builds internally and
    # raises "got multiple values for keyword argument 'base_url'".
    native_llm = OllamaLLM(
        model_name="qwen2.5:14b",
        host=OLLAMA_HOST,
        model_params={"temperature": 0.1, "num_ctx": 8192}
    )
    native_embedder = OllamaEmbeddings(
        model="nomic-embed-text",
        host=OLLAMA_HOST
    )

    pipeline = SimpleKGPipeline(
        llm=native_llm,
        driver=graph_store._driver,
        embedder=native_embedder,
        entities=node_labels,
        relations=rel_types,
        from_file=True,
    )

    # SimpleKGPipeline only exposes an async run_async(), no sync run().
    # This function runs inside a worker thread (via asyncio.to_thread in
    # process_file_background), so there's no event loop already running
    # here - asyncio.run() is safe and creates one for this call.
    result = asyncio.run(pipeline.run_async(file_path=file_path))
    logger.info(f"SimpleKGPipeline execution complete for {file_path}: {result}")

def process_file_background(file_path: str):
    logger.info(f"[{file_path}] Starting background ingestion process...")
    t_start = time.time()
    try:
        is_json = file_path.endswith(".json")
        if is_json:
            documents = load_json_records_stream(file_path)
        else:
            reader = SimpleDirectoryReader(input_files=[file_path])
            documents = reader.load_data()

        if not documents:
            logger.warning(f"[{file_path}] No valid text content found. Aborting ingestion.")
            return

        logger.info(f"[{file_path}] Loaded {len(documents)} document(s) in {time.time() - t_start:.1f}s")

        storage_context = get_storage_context()
        t0 = time.time()

        if is_json:
            leaf_nodes = documents
            logger.info(f"[{file_path}] Bypassed text chunking for JSON bundle: {len(leaf_nodes)} nodes ready.")
        else:
            logger.info(f"[{file_path}] Starting hierarchical node parsing...")
            all_nodes = hierarchical_parser.get_nodes_from_documents(documents)
            leaf_nodes = get_leaf_nodes(all_nodes)

            logger.info(f"[{file_path}] Storing {len(all_nodes)} total nodes in MongoDB docstore...")
            for i in range(0, len(all_nodes), 1000):
                storage_context.docstore.add_documents(all_nodes[i:i + 1000])

        logger.info(f"[{file_path}] Node preparation complete in {time.time() - t0:.1f}s")

        # Step C: Qdrant Vector embedding
        t0 = time.time()
        logger.info(f"[{file_path}] Starting Qdrant vector embedding for {len(leaf_nodes)} leaf nodes...")
        vector_index = VectorStoreIndex.from_vector_store(
            vector_store=storage_context.vector_store,
        )

        batch_size = 500
        total_qdrant_batches = (len(leaf_nodes) + batch_size - 1) // batch_size
        for i in range(0, len(leaf_nodes), batch_size):
            vector_index.insert_nodes(leaf_nodes[i:i + batch_size])
            logger.info(f"[{file_path}] Qdrant: Embedded and inserted batch {(i // batch_size) + 1}/{total_qdrant_batches}")

        logger.info(f"[{file_path}] Embedded all nodes into Qdrant in {time.time() - t0:.1f}s")

        # Step D: Knowledge Graph Ingestion
        if ENABLE_KG_EXTRACTION:
            t0 = time.time()
            logger.info(f"[{file_path}] Starting Knowledge Graph Extraction (ENABLE_KG_EXTRACTION=True)...")
            if is_json:
                ingest_json_batched_to_neo4j(documents, storage_context.graph_store)
                logger.info(f"[{file_path}] Batched Neo4j JSON Graph built in {time.time() - t0:.1f}s")
            else:
                try:
                    ingest_unstructured_via_neo4j_graphrag(file_path, storage_context.graph_store)
                    logger.info(f"[{file_path}] Native Neo4j GraphRAG Graph built in {time.time() - t0:.1f}s")
                except Exception as kg_err:
                    logger.error(f"[{file_path}] Knowledge Graph extraction failed: {kg_err}", exc_info=True)
        else:
             logger.info(f"[{file_path}] Skipping Knowledge Graph Extraction (ENABLE_KG_EXTRACTION=False).")

        logger.info(f"[{file_path}] Re-initializing RAG Engine with new data...")
        initialize_rag()
        logger.info(f"[{file_path}] Ingestion workflow fully completed successfully!")

    except Exception as e:
        logger.error(f"CRITICAL BACKGROUND ERROR on {file_path}: {e}", exc_info=True)

# --- Helpers for Neo4j Index Creation ---
def ensure_neo4j_indexes():
    try:
        driver = _get_neo4j_graph_store()._driver
        with driver.session() as session:
            session.run(
                "CREATE INDEX entity_name_type IF NOT EXISTS FOR (e:Entity) ON (e.name, e.type)"
            )
            session.run(
                f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX_NAME} IF NOT EXISTS "
                "FOR (n:Entity|Property) ON EACH [n.name, n.value]"
            )
        logger.info("Neo4j performance + full-text indexes verified/created successfully.")
    except Exception as e:
        logger.warning(f"Skipping Neo4j index creation (databases initializing): {e}")

@app.on_event("startup")
def startup_event():
    logger.info("Application starting up, waiting for database connections...")
    time.sleep(5)
    try:
        ensure_neo4j_indexes()
        initialize_rag()
    except Exception as e:
        logger.warning(f"Initialization waiting for databases or models: {e}")

@app.post("/v1/files/ingest")
async def ingest_file(file: UploadFile = File(...)):
    logger.info(f"Received upload request for file: {file.filename}")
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
    model: str = "graph-rag-qwen"
    messages: List[ChatMessage]
    stream: Optional[bool] = True
    temperature: Optional[float] = None

def _sse_chunk(model: str, content: Optional[str] = None, finish_reason: Optional[str] = None) -> str:
    """Builds one OpenAI-style SSE `data: {...}\\n\\n` chunk."""
    payload = {
        "id": "chatcmpl-graphrag",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": content} if content is not None else {},
            "finish_reason": finish_reason,
        }],
    }
    return f"data: {json.dumps(payload)}\n\n"

async def _to_async_iter(sync_gen):
    """Adapts a plain sync generator so it can be consumed with `async for`."""
    for item in sync_gen:
        yield item

@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "llamaindex",
            }
            for model_name in sorted(ALLOWED_CHAT_MODELS)
        ],
    }

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    global query_engine
    if not query_engine:
        raise HTTPException(status_code=503, detail="RAG Engine initializing, try again shortly...")

    user_query = request.messages[-1].content

    # OpenWebUI sends the user's configured system prompt as a role="system"
    # message (usually first in the list), and the selected chat model in
    # `request.model`. Build a fresh, request-scoped query engine from these
    # rather than mutating the shared global one, so concurrent requests
    # with different models/personas can't race each other.
    system_messages = [m.content for m in request.messages if m.role == "system"]
    system_prompt = system_messages[-1] if system_messages else DEFAULT_SYSTEM_PROMPT

    llm = get_chat_llm(request.model, request.temperature)
    request_query_engine = build_query_engine(llm=llm, system_prompt=system_prompt)

    async def event_generator():
        try:
            streaming_response = await request_query_engine.aquery(user_query)
            token_iter = (
                streaming_response.async_response_gen()
                if hasattr(streaming_response, "async_response_gen")
                else _to_async_iter(streaming_response.response_gen)
            )
            async for token in token_iter:
                if token:
                    yield _sse_chunk(request.model, content=token)
            yield _sse_chunk(request.model, finish_reason="stop")
        except Exception as e:
            yield _sse_chunk(request.model, content=f"[error] {e}", finish_reason="stop")

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
