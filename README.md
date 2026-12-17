# DocuMind Backend

**An AI-powered document question-answering backend built with FastAPI, Google Gemini, PostgreSQL, and RAG (Retrieval-Augmented Generation).**

DocuMind allows users to upload documents, ask questions about their content, and receive AI-generated answers with relevant source references.

## Overview

DocuMind Backend provides the APIs and services required to power the DocuMind AI document assistant.

It supports document processing, embedding generation, hybrid retrieval, AI-powered question answering, user authentication, and persistent chat history.

## Features

- **User Authentication:** Secure registration and login using password hashing and JWT authentication.
- **Document Upload:** Upload PDF and DOCX files.
- **Webpage Ingestion:** Add website URLs and extract their content.
- **Document Processing:** Extract text and split documents into smaller chunks.
- **Vector Embeddings:** Generate embeddings using Google Gemini.
- **Hybrid Search:** Combine keyword-based BM25 retrieval and vector similarity search.
- **AI Question Answering:** Generate contextual answers using Gemini.
- **LangGraph Agent:** Choose a path for each question and call tools when needed.
- **Human-in-the-Loop:** Ask for clarification, and for approval before any web search.
- **Source References:** Return document references with page or paragraph information.
- **Chat History:** Save and retrieve previous conversations.
- **User Data Isolation:** Keep documents, chunks, and conversations associated with their respective users.
- **RAG Evaluation:** Evaluate answer quality using DeepEval and a Groq-based LLM judge.
- **Observability:** Track AI operations using Langfuse.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.14+ | Backend development |
| FastAPI | REST API development |
| PostgreSQL | Persistent database |
| Aiven | Managed PostgreSQL hosting |
| pgvector | Vector storage and similarity search |
| SQLAlchemy | Database ORM |
| Google Gemini | LLM and embeddings |
| LangChain | Document processing and retrieval |
| LangGraph | Agent workflow |
| Tavily | Web search |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Combining search results |
| DeepEval | RAG evaluation |
| Groq | Evaluation LLM judge |
| JWT | Authentication |
| Langfuse | Observability |
| uv | Python dependency management |

## Project Structure

```text
documind-backend/
│
├── agent/
│   ├── graph.py
│   ├── service.py
│   └── tools.py
│
├── api/
│   ├── routes_agent.py
│   ├── routes_auth.py
│   ├── routes_chat.py
│   ├── routes_documents.py
│   ├── chat_service.py
│   ├── ingest_service.py
│   ├── security.py
│   ├── schemas.py
│   └── schemas_chat.py
│
├── database/
│   ├── connection.py
│   ├── session.py
│   ├── models.py
│   ├── crud.py
│   ├── chunk_store.py
│   └── init_db.py
│
├── u1/
│   ├── pdf_loader.py
│   ├── docx_loader.py
│   ├── web_loader.py
│   ├── ingestion_pipeline.py
│   └── hybrid_search.py
│
├── .deepeval/
│   ├── judge.py
│   ├── run_eval.py
│   ├── questions.json
│   └── thresholds.json
│
├── eval/
│   ├── compant policy.pdf
│   └── results.json
│
├── test/
│
├── main.py
├── pyproject.toml
├── uv.lock
├── .env.example
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/abhinavsharma895/documind-backend.git

cd documind-backend
```

### 2. Install uv

If uv is not installed:

```bash
pip install uv
```

### 3. Install dependencies

```bash
uv sync
```

### 4. Configure environment variables

Create a `.env` file in the project root.

Copy the example configuration:

```bash
cp .env.example .env
```

On Windows PowerShell, you can also use:

```powershell
Copy-Item .env.example .env
```

Configure the following variables:

```env
# Google Gemini
GOOGLE_API_KEY=your_google_api_key

# PostgreSQL / Aiven
PGUSER=your_database_username
PGPASSWORD=your_database_password
PGHOST=your_database_host
PGPORT=your_database_port
PGDATABASE=your_database_name

# Frontend
DOCUMIND_API_URL=your_frontend_url

# Authentication
JWT_SECRET=your_secure_random_secret
TOKEN_MINUTES=60

# Web search (agent)
TAVILY_API_KEY=your_tavily_api_key

# DeepEval
DEEPEVAL_TELEMETRY_OPT_OUT=YES
GROQ_API_KEY=your_groq_api_key
JUDGE_MODEL=openai/gpt-oss-120b

# Langfuse
LANGFUSE_SECRET_KEY=your_langfuse_secret
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

**Important:** Never upload your actual `.env` file or API keys to GitHub.

### 5. Initialize the database

Make sure your PostgreSQL database is available and configured.

Run:

```bash
uv run python -m database.init_db
```

This initializes the pgvector extension and creates the required database tables.

### 6. Start the backend

```bash
uv run uvicorn main:app --reload
```

The backend will run at:

```text
http://127.0.0.1:8000
```

### 7. Open API documentation

FastAPI automatically generates interactive API documentation.

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health Check: http://127.0.0.1:8000/health

## API Endpoints

### Authentication

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/register` | Register a new user |
| POST | `/auth/login` | Login and receive JWT token |
| GET | `/auth/me` | Get logged-in user details |

### Documents

| Method | Endpoint | Description |
|---|---|---|
| GET | `/documents` | Get uploaded documents |
| POST | `/documents/upload` | Upload PDF or DOCX |
| POST | `/documents/url` | Ingest webpage using URL |
| DELETE | `/documents/{document_id}` | Delete a document |

### Agent

| Method | Endpoint | Description |
|---|---|---|
| POST | `/agent/chat` | Ask the agent a question |
| POST | `/agent/resume` | Answer a clarification or approve a web search |

### Chat

| Method | Endpoint | Description |
|---|---|---|
| POST | `/chat` | Ask questions about documents |
| POST | `/conversations/exchange` | Save a question-answer exchange |
| GET | `/conversations` | Get conversation history |
| GET | `/conversations/{conversation_id}` | Get conversation messages |
| DELETE | `/conversations/{conversation_id}` | Delete a conversation |

Protected endpoints require a valid JWT access token.

## RAG Architecture

DocuMind uses Retrieval-Augmented Generation (RAG) to answer questions using uploaded documents.

```text
          User Uploads Document
                   |
                   v
          PDF / DOCX / Webpage
                   |
                   v
            Text Extraction
                   |
                   v
             Text Chunking
                   |
                   v
          Gemini Embeddings
                   |
                   v
       PostgreSQL + pgvector
                   |
                   |
          User Asks Question
                   |
                   v
          Retrieval Pipeline
                   |
           +-------+-------+
           |               |
           v               v
        BM25 Search    Vector Search
           |               |
           +-------+-------+
                   |
                   v
       Reciprocal Rank Fusion
                   |
                   v
          Top Relevant Chunks
                   |
                   v
           Gemini LLM
                   |
                   v
       Answer + Source References
                   |
                   v
               User
```

## Agent Workflow 

A LangGraph agent decides how to handle each question.

```mermaid
flowchart TD
    Q[Question] --> R[route]
    R -->|ambiguous| C[clarify: ask the user]
    C --> R
    R --> S[simple]
    R --> M[multi]
    R --> K[calculation]
    R --> Y[summary]
    R --> T[small talk]
    R -->|outside, web allowed| A[ask approval]
    A --> O[outside]
    R -->|outside, web off| O
```

| Route | What it does |
|---|---|
| `simple` | One search, then answer |
| `multi` | Up to 4 sub-queries, results merged without duplicates |
| `calculation` | Search, then exact arithmetic or date differences with a calculator tool |
| `summary` | Map-reduce summary of the selected documents, or all of them |
| `outside` | Web search if approved, otherwise a refusal |
| `small_talk` | Short friendly reply, no search |

**Tools:** `retrieve_documents`, `calculator`, `summarize_document`, `web_search`

**Safety limits:**

- The agent asks for clarification at most once.
- The calculator does not use `eval`.
- Web answers are labelled as coming from the web.
- Users can only resume their own runs.
- Paused runs are saved in PostgreSQL, so they survive a server restart.

### Example

`POST /agent/chat`

```json
{"question": "How many days are in the odd semester?", "mode": "hybrid", "allow_web": true}
```

The response `status` is either `completed` or `needs_input`. If input is needed, send it to `POST /agent/resume`:

```json
{"run_id": "<run_id>", "answer": "handbook.pdf"}
```

For web search approval, send `"approved": true` or `false` instead of `answer`.

## Search Modes

DocuMind supports three retrieval modes:

| Mode | Description |
|---|---|
| `keyword` | Retrieves relevant content using BM25 |
| `vector` | Retrieves semantically similar content using embeddings |
| `hybrid` | Combines keyword and vector search using Reciprocal Rank Fusion |

The default retrieval mode is `hybrid`.

## RAG Evaluation

DocuMind uses DeepEval to measure the quality of its RAG pipeline.

Four evaluation metrics are implemented:

| Metric | Purpose |
|---|---|
| Answer Relevancy | Measures whether the answer addresses the question |
| Faithfulness | Measures whether the answer is supported by retrieved context |
| Contextual Precision | Measures the relevance of retrieved context |
| Contextual Recall | Measures how much relevant information was retrieved |

Groq is used as the evaluation judge, while Gemini generates the application answers.

### Run evaluation

Configure `EVAL_EMAIL` and `EVAL_DOCUMENT` in your environment with an existing user's email and an uploaded document's filename.

Run all metrics:

```bash
uv run python .deepeval/run_eval.py
```

Run an individual metric:

```bash
uv run python .deepeval/run_eval.py faithfulness
```

Other supported metrics:

```text
answer_relevancy
faithfulness
contextual_precision
contextual_recall
```

Evaluation results are stored in:

```text
.deepeval/results.json
.deepeval/results_detail.json
```

## Testing

Run the test suite using:

```bash
uv run pytest
```

## Security

- Passwords are hashed using bcrypt.
- JWT tokens are used for authentication.
- Protected endpoints identify users through their authentication token.
- Document and conversation queries are scoped to the authenticated user.
- Uploaded files have a 10 MB size limit.
- Only PDF and DOCX uploads are supported.
- URL ingestion includes checks against private and local network addresses.



If you find this project useful, consider giving the repository a star!
