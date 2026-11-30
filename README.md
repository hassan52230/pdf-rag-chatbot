# PDF RAG Chatbot

A chatbot that answers questions about your internal PDF documents (handbooks, policies, contracts,
manuals, reports) in plain language. Every answer is **grounded** in the documents and cites the
exact file and page it came from. If the answer isn't in the documents, the bot says so instead of guessing.

It's built with **Retrieval-Augmented Generation (RAG)**:

- **pypdf** extracts the text of each page
- a **recursive chunker** splits it into overlapping chunks
- **OpenAI embeddings** turn each chunk into a vector, stored in **ChromaDB** on disk
- for each question, the most similar chunks are retrieved and sent to the **OpenAI chat API**
  with strict instructions to answer only from them

You can use it from a **web UI** (Streamlit) or the **terminal**.

## How it works

```
        INDEXING (once per document)                         ASKING (every question)

 PDF ──► extract text ──► split into ──► embed ──►  ChromaDB  ◄── embed ◄── question
          per page        ~1000-char      (OpenAI)  (vectors +      │
                          chunks with                 text +        ▼
                          200 overlap                 file/page)   top 5 similar chunks
                                                                    │
                                                                    ▼
                                           OpenAI chat: "answer ONLY from these excerpts, cite [n]"
                                                                    │
                                                                    ▼
                                                 plain-language answer + sources (file, page)
```

**Why chunks?** Whole documents are too long to send with every question, and most of a document
is irrelevant to any single question. Small chunks let the search pick out just the relevant passages.
The 200-character overlap means a sentence on a chunk boundary still appears whole in one chunk.

**Why page-level chunks?** Each page is chunked on its own, so every chunk knows its exact page
number and citations like "handbook.pdf, page 12" are always correct.

**Follow-up questions.** Questions like *"and what about part-time staff?"* are rewritten into a
standalone question using the chat history before searching, so retrieval still finds the right text.

**Re-indexing is incremental.** Each file's SHA-256 hash is stored. Unchanged PDFs are skipped;
changed PDFs have their old chunks replaced.

## Project structure

```
pdf-rag-chatbot/
├── app.py               # Streamlit web UI (upload, index, chat, view sources)
├── chat.py              # Terminal chatbot
├── ingest.py            # Index PDFs into ChromaDB
├── config.py            # API key (empty by default) and all settings
├── rag/
│   ├── loader.py        # PDF -> cleaned text per page
│   ├── chunker.py       # Recursive, overlapping text splitter
│   ├── vector_store.py  # OpenAI embeddings + ChromaDB storage and search
│   ├── ingest.py        # load -> chunk -> embed -> store pipeline
│   └── chatbot.py       # Retrieval, prompt building, grounded answers, chat history
├── tests/               # Offline tests (no API key needed)
├── data/docs/           # Put your PDFs here (git-ignored)
└── chroma_db/           # Vector database, created automatically (git-ignored)
```

## Setup

Requires **Python 3.10+**.

```bash
git clone https://github.com/hassan52230/pdf-rag-chatbot.git
cd pdf-rag-chatbot
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Add your OpenAI API key

The key is left empty on purpose. Use **one** of these options:

1. Copy `.env.example` to `.env` and set `OPENAI_API_KEY=sk-...` (recommended — `.env` is git-ignored), **or**
2. Open `config.py` and set `OPENAI_API_KEY = "sk-..."` (don't commit it), **or**
3. `export OPENAI_API_KEY=sk-...` in your shell.

## Usage

### Option A — Web UI

```bash
streamlit run app.py
```

Upload PDFs in the sidebar, click **Index uploaded PDFs**, then ask questions. Each answer has a
**Sources** section showing the file, page and the exact text used.

### Option B — Terminal

1. Copy your PDFs into `data/docs/`, then index them:

```bash
python ingest.py
```

2. Start chatting:

```bash
python chat.py
```

```
You: How many vacation days do new employees get?

Bot: New employees get 25 vacation days per year [1]. Unused days can be carried
over until March 31 of the next year [2].

Sources:
  [1] employee_handbook.pdf, page 4 (similarity 0.71)
  [2] employee_handbook.pdf, page 5 (similarity 0.64)
```

Ask a single question and exit: `python chat.py -q "What is the travel expense limit?"`.
Add `--show-context` to print the retrieved text. Type `reset` to clear the conversation.

### Ingestion options

| Command | What it does |
|---------|--------------|
| `python ingest.py` | Index every PDF in `data/docs/` (skips unchanged files) |
| `python ingest.py path/to/file.pdf` | Index one file or another folder |
| `python ingest.py --force` | Re-index even unchanged files |
| `python ingest.py --reset` | Delete the whole index, then index |
| `python ingest.py --list` | Show indexed documents |

### Use it from Python

```python
from rag import build_chatbot, build_store, ingest_path

ingest_path("data/docs", build_store())
bot = build_chatbot()
answer = bot.ask("What is our remote work policy?")
print(answer.text)
for source in answer.sources:
    print(source.source, source.page, source.score)
```

## Configuration

Every setting is in `config.py` and can be overridden in `.env` or as an environment variable.

| Setting | Default | Meaning |
|---------|---------|---------|
| `OPENAI_API_KEY` | `""` | Your OpenAI key |
| `CHAT_MODEL` | `gpt-4o-mini` | Model that writes the answers |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model that creates the vectors |
| `CHUNK_SIZE` | `1000` | Max characters per chunk |
| `CHUNK_OVERLAP` | `200` | Characters shared between neighbouring chunks |
| `TOP_K` | `5` | Chunks retrieved per question |
| `MIN_SCORE` | `0.2` | Ignore chunks less similar than this; if none are left, reply "couldn't find" without an LLM call (0 = off) |
| `HISTORY_TURNS` | `3` | Previous Q&A turns kept as context |
| `REWRITE_FOLLOWUPS` | `true` | Rewrite follow-up questions before searching |
| `DOCS_DIR` | `data/docs` | Where PDFs are read from / uploads saved |
| `CHROMA_DIR` | `chroma_db` | Where the vector database lives |

> If you change `EMBEDDING_MODEL`, `CHUNK_SIZE` or `CHUNK_OVERLAP`, rebuild the index with
> `python ingest.py --reset` so all chunks use the same settings.

## Running the tests

The tests use a fake embedding function and a fake OpenAI client, so they run offline and cost nothing:

```bash
pip install -r requirements-dev.txt
pytest
```

## Limitations and tips

- **Scanned PDFs** (images of text) have no extractable text. Run them through OCR first
  (e.g. `ocrmypdf input.pdf output.pdf`); `ingest.py` reports them as "without text".
- **Tables and multi-column layouts** may extract in an odd order; answers are still usually fine.
- Files are identified by **file name**, so two different PDFs with the same name will overwrite each other.
- **Privacy:** document text is sent to OpenAI to create embeddings and answers. The PDFs themselves
  and the vector database stay on your machine and are excluded from git. Check that this fits
  your company's data policy before indexing confidential documents.

## Author

**Hassan Ghaffar** · GitHub: [@hassan52230](https://github.com/hassan52230)

Questions, ideas or bug reports are welcome: open an issue on this repository.
