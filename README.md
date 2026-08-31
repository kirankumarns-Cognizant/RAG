# RAG Chatbot

A production-quality Retrieval-Augmented Generation (RAG) chatbot with:

- **Multi-format ingestion**: PDF, DOCX, TXT, CSV, HTML, Markdown
- **Smart chunking**: Automatic semantic vs. fixed-size strategy selection
- **BGE embeddings**: BAAI/bge-large-en-v1.5 with query prefix support
- **ChromaDB vector store**: Persistent, with deterministic chunk IDs
- **Cross-encoder reranking**: BAAI/bge-reranker-v2-m3
- **Agentic loop**: LangGraph with grade → rewrite → generate cycle
- **Multi-provider LLM**: Anthropic, OpenAI, or Ollama
- **User feedback**: SQLite-backed rating + comment system
- **Polished Streamlit UI**: Citations, confidence badges, feedback widgets

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

> **Note:** `.env` and `.env.example` are excluded from version control. Create your own `.env` file in the project root before running the application.

```bash
# Create .env manually or copy the template below
touch .env
```

Populate `.env` with the following variables:

```dotenv
# LLM Provider: "anthropic" or "openai" or "ollama"
LLM_PROVIDER=anthropic

# Anthropic
ANTHROPIC_API_KEY=your-anthropic-api-key
ANTHROPIC_MODEL=claude-sonnet-4-6

# OpenAI (if using openai provider)
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4o

# Ollama (if using ollama provider)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1

# Embedding model
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5

# Reranker model
RERANKER_MODEL=BAAI/bge-reranker-v2-m3

# ChromaDB
CHROMA_PERSIST_DIR=./data/chroma_db
CHROMA_COLLECTION_NAME=rag_documents

# Chunking defaults
DEFAULT_CHUNK_SIZE=512
DEFAULT_CHUNK_OVERLAP=64
MAX_RETRIEVAL_CANDIDATES=20
TOP_K_AFTER_RERANK=5

# Backend
BACKEND_HOST=localhost
BACKEND_PORT=8000

# Feedback DB
FEEDBACK_DB_URL=sqlite:///./data/feedback.db
```

### 3. Run the application

```bash
chmod +x run.sh
./run.sh
```

- Backend API: http://localhost:8000
- Frontend UI: http://localhost:8501
- API docs: http://localhost:8000/docs

## Project Structure

```
rag-chatbot/
├── requirements.txt          # All Python dependencies
├── run.sh                    # Start both backend and frontend
├── backend/
│   ├── main.py               # FastAPI app with lifespan, CORS, routing
│   ├── config.py             # Pydantic-settings configuration + LLM client factory
│   ├── api/
│   │   ├── ingest.py         # Document upload/folder ingestion endpoints
│   │   ├── chat.py           # Query + health check endpoints
│   │   └── feedback.py       # Feedback submit + stats endpoints
│   ├── core/
│   │   ├── chunker.py        # SmartChunker: semantic + fixed strategies
│   │   ├── embedder.py       # SentenceTransformer singleton with BGE prefix
│   │   ├── vectorstore.py    # ChromaDB wrapper with upsert/query/delete
│   │   ├── reranker.py       # CrossEncoder reranker singleton
│   │   ├── retriever.py      # Pipeline: embed → vector search → rerank
│   │   └── agent.py          # LangGraph agentic RAG loop
│   ├── models/
│   │   ├── database.py       # SQLAlchemy engine, session, Base, init_db
│   │   └── feedback.py       # FeedbackEntry ORM + Pydantic schemas
│   └── utils/
│       ├── exceptions.py     # Custom exception hierarchy with UI metadata
│       └── file_parser.py    # Multi-format file parser
└── frontend/
    └── app.py                # Streamlit chatbot UI
```

## LLM Providers

Set `LLM_PROVIDER` in `.env`:

| Provider    | Config keys needed                              |
|-------------|------------------------------------------------|
| `anthropic` | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`         |
| `openai`    | `OPENAI_API_KEY`, `OPENAI_MODEL`               |
| `ollama`    | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` (no key needed) |

## API Endpoints

| Method | Path                        | Description                        |
|--------|-----------------------------|------------------------------------|
| POST   | /api/ingest/file            | Upload and ingest a file           |
| POST   | /api/ingest/folder          | Ingest all files in a folder       |
| GET    | /api/ingest/sources         | List indexed source files          |
| DELETE | /api/ingest/source          | Remove a source from the index     |
| POST   | /api/chat/query             | Submit a query (agentic RAG)       |
| GET    | /api/chat/health            | Component health status            |
| POST   | /api/feedback/submit        | Submit rating + comment            |
| GET    | /api/feedback/stats         | Aggregate feedback statistics      |
| GET    | /health                     | Overall system health              |
