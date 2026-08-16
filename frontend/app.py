import time
import requests
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Graph RAG Ingestion Portal", page_icon="🕸️", layout="wide"
)

# API Endpoint URL
BACKEND_URL = "http://llama-backend:8000"

# Initialize session state for recently ingested items
if "ingested_items" not in st.session_state:
    st.session_state.ingested_items = []


# --- Helper Functions ---
@st.cache_data(ttl=5, show_spinner=False)
def check_api_health():
    """Checks if FastAPI llama-backend is reachable (cached briefly to avoid
    hitting the backend on every Streamlit rerun, which happens on every
    widget interaction)."""
    try:
        res = requests.get(f"{BACKEND_URL}/v1/models", timeout=3)
        return res.status_code == 200
    except requests.exceptions.RequestException:
        return False


def ingest_file_to_backend(uploaded_file):
    """Sends uploaded file to FastAPI /v1/files/ingest endpoint."""
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    try:
        response = requests.post(
            f"{BACKEND_URL}/v1/files/ingest", files=files, timeout=60
        )
        try:
            body = response.json()
        except ValueError:
            body = {"detail": f"Non-JSON response (HTTP {response.status_code}): {response.text[:200]}"}
        return response.status_code == 200, body
    except requests.exceptions.RequestException as e:
        return False, {"detail": str(e)}


# --- Sidebar API Status ---
st.sidebar.title("System Status")
is_api_online = check_api_health()

if is_api_online:
    st.sidebar.success("🟢 API Connected (`llama-backend`)")
else:
    st.sidebar.error("🔴 API Offline (`llama-backend`)")
    if st.sidebar.button("Retry Connection"):
        check_api_health.clear()
        st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("Graph RAG Stack: Qdrant + Neo4j + Ollama")

# --- Main Page Layout ---
st.title("🕸️ Graph RAG Document Ingestion")
st.subheader("Ingest files into Qdrant Vector DB & Neo4j Knowledge Graph")

# File Upload Widget
uploaded_file = st.file_uploader(
    "Choose a file to ingest",
    type=["json", "pdf", "txt", "md", "docx"],
    help="Supports structured JSON, PDFs, and text documents.",
)

if uploaded_file is not None:
    # Display File Details
    st.info(
        f"📄 **Selected:** `{uploaded_file.name}` ({round(uploaded_file.size / 1024, 2)} KB)"
    )

    if st.button("🚀 Ingest Document", disabled=not is_api_online):
        # Progress and status indicator
        with st.status(
            f"Ingesting `{uploaded_file.name}` into backend...", expanded=True
        ) as status:
            st.write("📤 Uploading payload to FastAPI endpoint...")
            success, result = ingest_file_to_backend(uploaded_file)

            if success:
                status.update(
                    label=f"✅ `{uploaded_file.name}` queued for background indexing!",
                    state="complete",
                )
                st.toast(f"Ingestion started for {uploaded_file.name}", icon="🚀")

                # Store in Session State history (capped to the most recent
                # 50 so a long-running session doesn't grow this unbounded)
                st.session_state.ingested_items.insert(
                    0,
                    {
                        "filename": uploaded_file.name,
                        "size_kb": round(uploaded_file.size / 1024, 2),
                        "timestamp": time.strftime("%H:%M:%S"),
                        "status": "Queued (Background Processing)",
                    },
                )
                st.session_state.ingested_items = st.session_state.ingested_items[:50]
            else:
                status.update(
                    label=f"❌ Ingestion failed for `{uploaded_file.name}`",
                    state="error",
                )
                st.error(
                    f"Error details: {result.get('detail', 'Unknown error')}"
                )

# --- Recently Ingested List ---
st.markdown("---")
st.subheader("📋 Recently Ingested Items (This Session)")

if not st.session_state.ingested_items:
    st.write("_No items ingested in this session yet._")
else:
    for item in st.session_state.ingested_items:
        with st.container():
            col1, col2, col3 = st.columns([3, 2, 2])
            col1.write(f"📄 **{item['filename']}**")
            col2.write(f"⏱️ {item['timestamp']} ({item['size_kb']} KB)")
            col3.caption(f"Status: {item['status']}")
            st.divider()