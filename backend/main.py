import os
import re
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

from qdrant_client import QdrantClient, AsyncQdrantClient

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    PropertyGraphIndex,
    Document,
    PromptTemplate
)
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever, AutoMergingRetriever
from llama_index.core.indices.property_graph import (
    PGRetriever,
    CustomPGRetriever,
    CUSTOM_RETRIEVE_TYPE,
)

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

FULLTEXT_INDEX_NAME = "entity_property_fts"

query_engine = None


# --- LLM and Embedding Configuration ---

# 1. Synthesis LLM (Gemma 4) - Tuned for expressive, natural, and expansive responses
chat_llm = Ollama(
    model="gemma4:12b",
    base_url=OLLAMA_HOST,
    request_timeout=300.0,
    temperature=0.8,  # Higher temperature for less stifled, more natural writing
    additional_kwargs={
        "num_ctx": 8192,
        "num_batch": 2048,
        "top_p": 0.95,  # Broader token sampling for creativity
        "system": "You are a helpful, brilliant, and expressive AI engineering collaborator. Provide thorough, detailed, and conversational answers without being overly rigid or terse.",
    },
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
    """Initializes synchronous and asynchronous connections to Qdrant, Neo4j, and MongoDB."""
    qdrant_client = QdrantClient(url=QDRANT_URL)
    async_qdrant_client = AsyncQdrantClient(url=QDRANT_URL)  # <--- Initialize async client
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

    # Pass both client and aclient to QdrantVectorStore
    vector_store = QdrantVectorStore(
        client=qdrant_client,
        aclient=async_qdrant_client,
        collection_name=collection_name
    )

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


# --- Fast, LLM-free retriever over the Entity/Property graph ---

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on",
    "for", "and", "or", "what", "who", "which", "how", "does", "did", "do",
    "with", "that", "this", "it", "be", "has", "have", "had", "as", "by",
}
_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+")


class FastKeywordPGRetriever(CustomPGRetriever):
    """
    Zero-LLM full-text retriever over the Entity/Property graph built by
    ingest_json_batched_to_neo4j().

    This replaces PropertyGraphIndex's default sub-retriever. With
    embed_kg_nodes=False and no explicit sub_retrievers, LlamaIndex falls
    back to LLMSynonymRetriever, which calls Settings.llm (the same heavy
    chat model used for the final answer) to brainstorm synonyms *before*
    the graph is even touched. That's a full extra sequential Ollama call
    on every single query - it was almost certainly the biggest chunk of
    "slow retrieval". This retriever does a plain Neo4j full-text keyword
    lookup instead: no LLM round trip, just a Cypher call.
    """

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
            # Don't let a graph-side hiccup (e.g. index not ready yet) take
            # down the whole hybrid query - just fall back to vector-only.
            print(f"FastKeywordPGRetriever error (returning no graph context): {e}")
            return []

    async def acustom_retrieve(self, query_str: str) -> CUSTOM_RETRIEVE_TYPE:
        return await asyncio.to_thread(self.custom_retrieve, query_str)


def build_query_engine():
    """Builds an optimized Hybrid Query Engine that streams tokens as they're
    generated and skips the LLM synonym-expansion hop on the graph side."""
    storage_context = get_storage_context()

    # 1. Fast Vector Retriever (Qdrant)
    vector_store = storage_context.vector_store
    vector_index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    vector_retriever = vector_index.as_retriever(similarity_top_k=4)

    # 2. Fast Graph Retriever (Neo4j) - full-text keyword lookup, no LLM call
    kg_retriever = PGRetriever(
        sub_retrievers=[
            FastKeywordPGRetriever(storage_context.graph_store, similarity_top_k=2)
        ]
    )

    # 3. Hybrid Fusion
    hybrid_retriever = QueryFusionRetriever(
        retrievers=[vector_retriever, kg_retriever],
        similarity_top_k=4,
        num_queries=1,
        mode="simple",
        use_async=True,
    )

    # Custom Prompt that encourages generalization and blending internal knowledge
    custom_qa_prompt = PromptTemplate(
        "We have provided some optional background context from our database below:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Using this context when relevant, but primarily relying on your vast general knowledge, reasoning, and training data, please answer the following question thoroughly and conversationally: {query_str}\n"
        "Answer: "
    )

    return RetrieverQueryEngine.from_args(
        retriever=hybrid_retriever,
        llm=chat_llm,
        text_qa_template=custom_qa_prompt,
        streaming=True,
        use_async=True,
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


_REL_TYPE_SAFE_RE = re.compile(r"[^A-Z0-9_]")


def _sanitize_rel_type(key: str) -> str:
    """Turn a JSON field name into a clean, stable Neo4j relationship type,
    e.g. 'target country' -> 'HAS_TARGET_COUNTRY'. Note: with dynamic
    relationship types the value is passed as a parameter, not spliced into
    the query text, so this is about naming hygiene, not injection safety."""
    rel = f"HAS_{key.upper().replace(' ', '_')}"
    rel = _REL_TYPE_SAFE_RE.sub("_", rel).strip("_")
    if not rel or not rel[0].isalpha():
        rel = f"REL_{rel}" if rel else "REL_UNKNOWN"
    return rel[:100]


def ingest_json_batched_to_neo4j(documents: List[Document], graph_store: Neo4jPropertyGraphStore):
    """
    Robust, high-performance batched Cypher ingestion that gives every edge
    its own real Neo4j relationship type (e.g. HAS_COUNTRY, HAS_SEVERITY)
    instead of a single generic RELATED_TO with the real type buried in a
    property. Uses Neo4j's dynamic relationship-type syntax `:$(expr)`,
    which needs Neo4j 5.20+ / 2025.x (Cypher 25).

    If you're on an older Neo4j without dynamic types, swap the MERGE line
    for the APOC equivalent (requires the APOC plugin):
        WITH i, p, row
        CALL apoc.merge.relationship(i, row.rel_type, {}, {}, p, {}) YIELD rel
        RETURN count(*)
    """
    driver = graph_store._driver

    payload = []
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
                    payload.append({
                        "main_name": name,
                        "node_type": node_type,
                        "rel_type": rel_type,
                        "prop_key": k,
                        "prop_val": str(item)[:300],
                    })

    chunk_size = 500
    with driver.session() as session:
        for i in range(0, len(payload), chunk_size):
            chunk = payload[i:i + chunk_size]
            query = (
                "UNWIND $batch as row "
                "MERGE (i:Entity {name: row.main_name, type: row.node_type}) "
                "MERGE (p:Property {value: row.prop_val, key: row.prop_key}) "
                "MERGE (i)-[r:$(row.rel_type)]->(p)"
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

# --- Helpers for Neo4j Index Creation ---
def ensure_neo4j_indexes():
    """Automatically ensures Neo4j performance + search indexes exist on startup."""
    try:
        graph_store = Neo4jPropertyGraphStore(
            username=NEO4J_USER,
            password=NEO4J_PASSWORD,
            url=NEO4J_URL,
        )
        driver = graph_store._driver
        with driver.session() as session:
            session.run(
                "CREATE INDEX entity_name_type IF NOT EXISTS FOR (e:Entity) ON (e.name, e.type)"
            )
            # Backs FastKeywordPGRetriever - a plain keyword lookup with no
            # LLM call involved. If you also ingest via the
            # SchemaLLMPathExtractor path and want that graph covered too,
            # add its label here (check with `CALL db.labels()`), e.g.
            # FOR (n:Entity|Property|__Entity__) ON EACH [n.name, n.value, n.text]
            session.run(
                f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX_NAME} IF NOT EXISTS "
                "FOR (n:Entity|Property) ON EACH [n.name, n.value]"
            )
        print("Neo4j performance + full-text indexes verified/created successfully.")
    except Exception as e:
        print(f"Skipping Neo4j index creation (databases initializing): {e}")

@app.on_event("startup")
def startup_event():
    time.sleep(5)
    try:
        ensure_neo4j_indexes()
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
            streaming_response = await query_engine.aquery(user_query)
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

        try:
            # AsyncStreamingResponse (streaming=True, use_async=True) exposes
            # async_response_gen(); fall back to the sync generator just in
            # case an older llama-index build returns a plain StreamingResponse.
            if hasattr(streaming_response, "async_response_gen"):
                token_source = streaming_response.async_response_gen()
                async for token in token_source:
                    if not token:
                        continue
                    payload = {
                        "id": "chatcmpl-graphrag",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
            else:
                for token in streaming_response.response_gen:
                    if not token:
                        continue
                    payload = {
                        "id": "chatcmpl-graphrag",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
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