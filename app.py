"""Streamlit web UI: upload PDFs, index them, and chat with them.

Run with:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

import config
from rag import build_chatbot, ingest_path

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")


@st.cache_resource
def get_bot():
    return build_chatbot()


try:
    bot = get_bot()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "sources"}]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Index uploaded PDFs", disabled=not uploads, use_container_width=True):
        docs_dir = Path(config.DOCS_DIR)
        docs_dir.mkdir(parents=True, exist_ok=True)
        with st.status("Indexing...", expanded=True) as status:
            for upload in uploads:
                target = docs_dir / Path(upload.name).name
                target.write_bytes(upload.getbuffer())
                ingest_path(
                    target, bot.store, config.CHUNK_SIZE, config.CHUNK_OVERLAP, progress=st.write
                )
            status.update(label="Indexing complete", state="complete")

    sources = bot.store.list_sources()
    st.caption(f"{len(sources)} document(s) · {bot.store.count()} chunks indexed")
    for name in sources:
        st.markdown(f"- {name}")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        bot.reset()
        st.rerun()

# ---------------------------------------------------------------- chat
st.title("📄 Chat with your PDFs")
st.caption("Answers come only from your indexed documents, with page-level citations.")


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources, start=1):
            st.markdown(f"**[{i}] {src.source} — page {src.page}** · similarity {src.score:.2f}")
            st.text(src.text[:800] + ("..." if len(src.text) > 800 else ""))


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                answer = bot.ask(question)
                text, sources = answer.text, answer.sources
            except Exception as exc:
                text, sources = f"Error: {exc}", []
        st.markdown(text)
        show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": text, "sources": sources})
