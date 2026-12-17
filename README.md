# 💊 PharmaVision AI

**Graph-RAG Drug-Drug Interaction Intelligence Platform**

PharmaVision AI combines an in-memory NetworkX drug–drug interaction (DDI) knowledge graph with semantic retrieval (`sentence-transformers` + NumPy cosine similarity) and LLM reasoning (Google Gemini, OpenAI, or AWS Bedrock) wrapped in input/output safety guardrails.

> **Disclaimer:** This project is for educational and research purposes only. It is **not** a certified medical device and must not be used for clinical decision-making.

---

## Architecture

```text
PharmaVision-AI/
├── main.py                      # Click CLI entry point
├── app/
│   ├── cli.py                   # CLI application (interaction, query, stats)
│   └── streamlit_app.py         # Streamlit UI (Interaction Check & Clinical Q&A)
├── backend/
│   ├── main.py                  # FastAPI backend & lifespan startup
│   └── api/
│       ├── models.py            # Pydantic request/response schemas
│       └── routes.py            # POST /api/analyze and POST /api/ask
├── ingestion/
│   ├── data_model.py            # Canonical DrugInteraction Pydantic model
│   ├── load_data.py             # CSV/TSV loader & schema mapping
│   └── synthesize_data.py       # Synthetic DDI reference pairs
├── graph/
│   ├── build_graph.py           # NetworkX (and optional Neo4j) graph builder
│   ├── query_graph.py           # Graph traversal, path finding, statistics
│   └── neo4j_client.py          # Optional Neo4j Cypher client (standalone)
├── rag/
│   ├── chunking.py              # Graph-to-TextChunk formatter
│   ├── embeddings.py            # SentenceTransformer (all-MiniLM-L6-v2) wrapper
│   └── retrieval.py             # In-memory NumPy + pickle VectorStore
├── llm/
│   ├── prompts.py               # Grounded clinical reasoning prompt templates
│   └── reasoning.py             # LLMReasoner (OpenAI, Google Gemini, Bedrock)
├── guardrails/
│   ├── safety.py                # Input sanitization, validation & disclaimers
│   └── integration.py           # Safe RAG + KG orchestration with fallback
├── scripts/
│   ├── build_dataset.py         # Combine raw datasets into cleaned CSV
│   └── build_vector_store.py    # Precompute embeddings & vector store cache
├── frontend/                    # Next.js web frontend (App Router)
├── data/
│   ├── raw/                     # Raw CSVs (mendeley_ddi, sample, synthesized)
│   ├── cleaned/                 # Combined canonical CSV
│   └── vector_store_cache/      # Precomputed chunks.pkl & embeddings.npy
├── tests/                       # Pytest test suite
├── generate_knowledge_graph.py  # Standalone 50-drug Matplotlib visualization
└── requirements.txt
```

---

## Quick Start

### 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add at least one LLM API key:

```bash
cp .env.example .env
```

Supported variables:
- `GOOGLE_API_KEY` — Google Gemini API key
- `OPENAI_API_KEY` — OpenAI API key (checked first by backend and CLI if set)
- `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_DEFAULT_REGION` — Optional AWS Bedrock support
- `NEXT_PUBLIC_API_URL` — Optional frontend backend URL (defaults to `http://localhost:8000`)

### 3. Prepare Data & Vector Cache (If Building From Raw CSVs)

```bash
python scripts/build_dataset.py
python scripts/build_vector_store.py
```

### 4. Run

**CLI (uses `sample_ddi_dataset.csv` by default, or pass `--data-file` / `--vector-store`):**
```bash
python main.py stats
python main.py interaction warfarin aspirin
python main.py query "What are the major interactions with warfarin?"
```

**FastAPI Backend:**
```bash
uvicorn backend.main:app --reload --port 8000
```

**Next.js Frontend (requires FastAPI backend running):**
```bash
cd frontend
npm install
npm run dev
```

**Streamlit UI:**
```bash
streamlit run app/streamlit_app.py
```

**Static 50-Drug Visualization:**
```bash
python generate_knowledge_graph.py
```

### 5. Tests

```bash
python -m pytest tests/ -v
```

---

## Dataset & Current Limitations

- **Dataset composition:** `combined_ddi_dataset.csv` (`222,729` rows) combines `mendeley_ddi.csv` (`222,696` rows), `synthesized_ddi.csv` (`26` rows), and `sample_ddi_dataset.csv` (`7` rows).
- **Severity coverage:** `mendeley_ddi.csv` does not include severity labels, clinical effects, or recommendations, so `222,696` records currently have `severity="unknown"` (`33` sample/synthesized records have `major` or `moderate` severity).
- **Vector retrieval:** Uses an in-memory NumPy cosine-similarity matrix persisted via `embeddings.npy` and `chunks.pkl` (not ChromaDB or FAISS).
- **API analysis scope:** `POST /api/analyze` ranks all drug pairs via the NetworkX graph and generates an LLM explanation for the highest-risk pair (`primary_alert`).
- **Python version:** `google-generativeai` is currently used for Gemini support and emits deprecation warnings in favor of `google-genai`; Python 3.11+ is recommended.

---

## Tech Stack

| Component | Implementation |
| :--- | :--- |
| **Knowledge Graph** | NetworkX (in-memory), optional standalone `Neo4jClient` |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dim) |
| **Vector Store** | NumPy + `pickle` (`data/vector_store_cache/`) |
| **LLM Integration** | Google Gemini (`google-generativeai`), OpenAI (`openai`), AWS Bedrock (`boto3`) |
| **Backend API** | FastAPI + Uvicorn + Pydantic v2 |
| **Web Frontend** | Next.js 16 + React 19; Streamlit UI |
| **CLI** | Click |
| **Testing** | pytest |
