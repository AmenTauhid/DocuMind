# DocuMind

A multi-agent document intelligence platform where specialized AI agents collaborate to ingest documents, answer questions via RAG, extract structured data, and generate analysis reports.

Built with LangChain, LangGraph, ChromaDB, FastAPI, and Anthropic Claude.

## Architecture

```mermaid
graph TD
    User[User] --> API[FastAPI]
    API --> Supervisor[Supervisor Agent<br/>LangGraph Orchestrator]
    Supervisor --> Classify[Intent Classifier]
    Classify -->|question| Researcher[Researcher Agent<br/>RAG Pipeline]
    Classify -->|extract| Extractor[Extractor Agent<br/>Structured JSON]
    Classify -->|analyze| Researcher
    Classify -->|report| Researcher
    Researcher -->|analyze/report| Analyst[Analyst Agent<br/>Cross-Doc Analysis]
    Analyst -->|report| ReportWriter[Report Writer Agent<br/>Markdown Reports]
    Researcher --> Synthesize[Synthesize Response]
    Extractor --> Synthesize
    Analyst --> Synthesize
    ReportWriter --> Synthesize
    Researcher --> VectorStore[(ChromaDB<br/>Vector Store)]
    Extractor --> VectorStore
    VectorStore --> Embeddings[Sentence Transformers<br/>all-MiniLM-L6-v2]
```

## Tech Stack

- **LLM:** Anthropic Claude (claude-sonnet-4-20250514) via `langchain-anthropic`
- **Agent Orchestration:** LangChain + LangGraph
- **Vector Store:** ChromaDB (local, persistent)
- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2, runs locally)
- **API:** FastAPI
- **Document Parsing:** PyPDF2, python-docx
- **Data Validation:** Pydantic

## Setup

### Prerequisites

- Python 3.11+
- An Anthropic API key

### Install with pip

```bash
# Clone and enter the project
cd documind

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Copy and configure environment
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# Run the server
uvicorn src.main:app --reload
```

### Install with Docker

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

docker compose up --build
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## API Usage

### Upload a document

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F "file=@sample_docs/company_policy.md"
```

### List ingested documents

```bash
curl http://localhost:8000/documents/
```

### Ask a question (auto-routed)

```bash
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the PTO policy?", "mode": "auto"}'
```

### Simple RAG query (no multi-agent)

```bash
curl -X POST http://localhost:8000/query/simple \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the PTO policy?"}'
```

### Extract structured data

```bash
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "Extract all financial figures", "mode": "extract"}'
```

### Generate an analysis report

```bash
curl -X POST http://localhost:8000/analyze/report \
  -H "Content-Type: application/json" \
  -d '{"topic": "Analyze the company financial health and product strategy"}'
```

### Compare documents

```bash
curl -X POST http://localhost:8000/analyze/compare \
  -H "Content-Type: application/json" \
  -d '{"query": "Compare the product timeline with the financial projections"}'
```

### Run evaluation

```bash
curl -X POST http://localhost:8000/eval/run \
  -H "Content-Type: application/json" \
  -d '{
    "cases": [
      {
        "question": "How many PTO days do employees get?",
        "expected_answer": "20 days per calendar year",
        "expected_sources": ["company_policy.md"]
      }
    ]
  }'
```

### Health check

```bash
curl http://localhost:8000/health
```

## Agent Capabilities

| Agent | Purpose | Output |
|---|---|---|
| **Supervisor** | Classifies intent and routes to agents | Orchestration trace |
| **Researcher** | RAG-based Q&A with citations | Answer + source citations |
| **Extractor** | Structured data extraction | JSON with sourced fields |
| **Analyst** | Cross-document analysis | Themes, contradictions, recommendations |
| **Report Writer** | Comprehensive report generation | Structured markdown report |

## Evaluation

The built-in evaluation framework measures:

- **Retrieval Precision:** What fraction of retrieved chunks were relevant
- **Retrieval Recall:** What fraction of relevant chunks were retrieved
- **F1 Score:** Harmonic mean of precision and recall
- **Answer Score (1-5):** LLM-as-judge correctness rating

Send test cases to `POST /eval/run` with question-answer pairs and expected sources.

## Project Structure

```
documind/
├── src/
│   ├── main.py              # FastAPI entry point
│   ├── config.py             # Settings (pydantic-settings)
│   ├── models/schemas.py     # Pydantic request/response models
│   ├── agents/               # AI agents
│   │   ├── supervisor.py     # LangGraph orchestrator
│   │   ├── researcher.py     # RAG Q&A agent
│   │   ├── extractor.py      # Data extraction agent
│   │   ├── analyst.py        # Analysis agent
│   │   └── report_writer.py  # Report generation agent
│   ├── core/                 # Core utilities
│   │   ├── llm.py            # ChatAnthropic factory
│   │   ├── embeddings.py     # Sentence-transformers setup
│   │   ├── vector_store.py   # ChromaDB wrapper
│   │   └── prompts.py        # All system prompts
│   ├── ingestion/            # Document ETL
│   │   ├── pipeline.py       # Ingestion orchestrator
│   │   ├── parsers.py        # File type parsers
│   │   ├── chunker.py        # Text splitting
│   │   └── preprocessor.py   # Text normalization
│   ├── evaluation/
│   │   └── metrics.py        # Retrieval & answer scoring
│   └── api/                  # Route handlers
│       ├── routes_documents.py
│       ├── routes_query.py
│       ├── routes_analyze.py
│       └── routes_eval.py
├── tests/
├── sample_docs/              # Demo documents
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```
