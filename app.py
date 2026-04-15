
import os
import time
import tempfile
from pathlib import Path

import streamlit as st
from openai import OpenAI

# -----------------------------
# Config
# -----------------------------
ALLOWED_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".cpp", ".c", ".cs", ".go", ".rs",
    ".php", ".rb", ".swift", ".kt", ".html", ".css", ".md", ".txt", ".json", ".yml", ".yaml",
    ".toml", ".xml", ".sql", ".sh", ".env.example"
}
SKIP_DIRS = {
    ".git", "node_modules", ".next", "dist", "build", "venv", ".venv", "__pycache__", ".idea", ".vscode"
}

st.set_page_config(page_title="Repository Chatbot", page_icon="💬", layout="wide")
st.title("💬 Repository Chatbot")
st.caption("Ask questions about your codebase using OpenAI file search.")

api_key = st.sidebar.text_input("OpenAI API Key", type="password")
repo_path = st.sidebar.text_input("Local repository path", value=".")
knowledge_name = st.sidebar.text_input("Knowledge base name", value="repo_knowledge_base")

if api_key:
    client = OpenAI(api_key=api_key)
else:
    client = None


def should_include(path: Path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return False
    if path.is_dir():
        return False
    suffix = path.suffix.lower()
    if suffix in ALLOWED_EXTENSIONS:
        return True
    if path.name == "Dockerfile" or path.name.endswith(".env.example"):
        return True
    return False


def collect_files(root: Path):
    files = []
    for p in root.rglob("*"):
        if should_include(p):
            files.append(p)
    return files


def create_vector_store(client: OpenAI, name: str):
    return client.vector_stores.create(name=name)


def upload_file(client: OpenAI, path: Path):
    with open(path, "rb") as f:
        result = client.files.create(file=f, purpose="assistants")
    return result.id


def attach_file_to_vector_store(client: OpenAI, vector_store_id: str, file_id: str):
    return client.vector_stores.files.create(vector_store_id=vector_store_id, file_id=file_id)


def wait_until_ready(client: OpenAI, vector_store_id: str, max_wait: int = 180):
    start = time.time()
    while time.time() - start < max_wait:
        listing = client.vector_stores.files.list(vector_store_id=vector_store_id)
        data = getattr(listing, "data", [])
        if data and all(getattr(item, "status", None) == "completed" for item in data):
            return True
        time.sleep(2)
    return False


def build_knowledge_base(client: OpenAI, root: str, name: str):
    root_path = Path(root).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Path not found: {root_path}")

    files = collect_files(root_path)
    if not files:
        raise ValueError("No supported files found in the repository.")

    vector_store = create_vector_store(client, name)
    uploaded = 0

    progress = st.progress(0)
    status = st.empty()

    for i, file_path in enumerate(files, start=1):
        status.write(f"Uploading: {file_path}")
        try:
            file_id = upload_file(client, file_path)
            attach_file_to_vector_store(client, vector_store.id, file_id)
            uploaded += 1
        except Exception as e:
            st.warning(f"Skipped {file_path.name}: {e}")
        progress.progress(i / len(files))

    ready = wait_until_ready(client, vector_store.id)
    if not ready:
        st.warning("Files were uploaded, but indexing is still in progress.")

    return vector_store.id, uploaded, len(files)


def ask_repo(client: OpenAI, vector_store_id: str, question: str):
    response = client.responses.create(
        model="gpt-4.1",
        input=[
            {
                "role": "system",
                "content": (
                    "You are a repository assistant. Answer only from the uploaded repository files. "
                    "Be precise. Mention filenames when relevant. If the answer is not in the repository, say so clearly."
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ],
        tools=[
            {
                "type": "file_search",
                "vector_store_ids": [vector_store_id],
                "max_num_results": 8,
            }
        ],
    )
    return response.output_text


if "vector_store_id" not in st.session_state:
    st.session_state.vector_store_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Build knowledge base", disabled=not client):
        try:
            vector_store_id, uploaded, total = build_knowledge_base(client, repo_path, knowledge_name)
            st.session_state.vector_store_id = vector_store_id
            st.success(f"Knowledge base ready. Uploaded {uploaded}/{total} files.")
            st.code(vector_store_id)
        except Exception as e:
            st.error(str(e))

with col2:
    if st.session_state.vector_store_id:
        st.info(f"Active vector store: {st.session_state.vector_store_id}")
    else:
        st.warning("Build the knowledge base first.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask something about your repository...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not client:
        answer = "Please enter your OpenAI API key in the sidebar first."
    elif not st.session_state.vector_store_id:
        answer = "Please build the knowledge base first."
    else:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = ask_repo(client, st.session_state.vector_store_id, prompt)
                except Exception as e:
                    answer = f"Error: {e}"
                st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})

st.divider()
st.markdown("### How to run")
st.code("pip install streamlit openai\nstreamlit run repo_chatbot_streamlit_app.py")
st.markdown("Keep your repository in the same folder as this app, or enter the full repo path in the sidebar.")
