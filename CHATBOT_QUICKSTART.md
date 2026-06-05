# RAG Chatbot - Quick Start Guide

## Overview

This is a **ChatGPT-style web interface** built on top of your existing RAG system. It provides:

- 📤 **Document Upload & Management** — Upload PDFs, TXT, DOCX files
- 💬 **Chat Interface** — Ask questions about uploaded documents  
- 🔍 **Semantic Search** — Vector + keyword search via MongoDB Atlas
- 🤖 **LLM Generation** — Gemini/OpenAI responses with citations
- 📊 **Debug Panel** — Inspect retrieval and generation details
- 💰 **Cost Tracking** — Monitor API usage and costs
- 🏥 **Health Checks** — System status and deployment readiness

## Architecture

The chatbot consists of:

1. **Backend** (`app.py`) — FastAPI server that wraps existing RAG services
2. **Frontend** (`static/index.html`) — ChatGPT-style web UI
3. **Document Folder** (`documents/`) — Uploaded files for ingestion
4. **Configuration** (`config/.env`) — Environment variables and credentials

**Key Services Used:**
- `IngestionPipeline` — Process documents into chunks + embeddings
- `StorageService` — Persist to MongoDB Atlas
- `RetrievalService` — Semantic search and ranking
- `GenerationService` — LLM response generation + citations
- `OperationsService` — Health checks, cost tracking, monitoring

---

## Prerequisites

### Required

- Python 3.10+
- MongoDB Atlas cluster (free tier OK)
- At least one API key from:
  - **Voyage AI** (for embeddings, default) — https://www.voyageai.com
  - OR **OpenAI** (GPT embeddings) — https://platform.openai.com
  - OR **Cohere** (embeddings) — https://cohere.ai
- At least one LLM API key:
  - **Google Gemini** (free tier available) — https://ai.google.dev
  - OR **OpenAI** (GPT-4) — https://platform.openai.com
  - OR **Anthropic** (Claude) — https://www.anthropic.com

### Optional

- **Cohere API Key** — If using Cohere embeddings
- **Anthropic API Key** — For future Claude support

---

## Installation & Setup

### 1. Verify Dependencies

The project uses existing packages from `src/`. Install FastAPI if not already present:

```bash
cd /path/to/project
pip install -r requirements-chatbot.txt
```

Or if you prefer to use your existing environment:

```bash
pip install fastapi uvicorn python-multipart
```

### 2. Create Environment File

Create `config/.env` with your credentials:

```env
# MongoDB
MONGODB_URI=mongodb+srv://user:password@cluster.mongodb.net/?retryWrites=true&w=majority
MONGODB_DB_NAME=lda_chatbot

# Embedding Provider (choose one)
VOYAGE_API_KEY=pa-YOUR_VOYAGE_KEY_HERE
# OR
# OPENAI_API_KEY=sk-YOUR_OPENAI_KEY_HERE
# OR
# COHERE_API_KEY=YOUR_COHERE_KEY_HERE

# LLM Provider (choose one)
GEMINI_API_KEY=AIza_YOUR_GEMINI_KEY_HERE
# OR
# OPENAI_API_KEY=sk-YOUR_OPENAI_KEY_HERE
# OR
# ANTHROPIC_API_KEY=sk-ant-YOUR_ANTHROPIC_KEY_HERE
```

**Get Your Keys:**

1. **MongoDB URI**
   - Go to MongoDB Atlas → Connect → Driver (Python)
   - Copy the connection string
   - Replace `<username>`, `<password>`, and database name

2. **Voyage AI** (Recommended for embeddings)
   - Sign up: https://www.voyageai.com/
   - Create API key in dashboard
   - Copy `pa-...` key

3. **Google Gemini** (Recommended for LLM)
   - Go to https://ai.google.dev/
   - Create API key (free tier available)
   - No credit card required

### 3. Verify Configuration

Check `config/config.json` for behavior settings:

```json
{
  "embedding_provider": "voyage",
  "embedding_model": "voyage-law-2",
  "embedding_dimensions": 1024,
  "llm_provider": "gemini",
  "model_name": "gemini-1.5-flash",
  "chunk_size": 1000,
  "top_k": 10,
  "enable_citations": true
}
```

Change `embedding_provider` or `llm_provider` if you're using different APIs.

### 4. Create Documents Folder (Optional)

```bash
mkdir -p documents
```

(Already created automatically, but you can pre-populate with documents)

---

## Running the Chatbot

### Start the Backend Server

```bash
python app.py
```

Or with uvicorn directly:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

You should see:

```
INFO:     Application startup complete
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Open the Web UI

Navigate to: **http://localhost:8000/ui**

You'll see the ChatGPT-style interface with:
- Upload area on the left
- Chat area on the right
- System status indicators
- Debug panel (toggle with 🐛 button)

---

## Usage Workflow

### 1. Upload Documents

1. Click the **upload area** or drag-and-drop files
2. Supported formats: **PDF**, **TXT**, **DOCX**
3. Wait for "✅ Document uploaded" message
4. Document appears in sidebar with chunk count

### 2. Ask Questions

1. Type a question in the **message input box**
2. Click **Send** or press **Enter**
3. The system will:
   - **Embed your query** (Voyage/OpenAI/Cohere)
   - **Search MongoDB** (vector + keyword)
   - **Rank results** (relevance + thresholds)
   - **Build context** (top chunks)
   - **Generate response** (Gemini/OpenAI)
   - **Extract citations** (document name + page)
4. View the answer with sources

### 3. Debug Information

1. Click **🐛 Debug Panel** button
2. View:
   - **Retrieval**: Search results, scores
   - **Generation**: Prompt, tokens used
   - **Costs**: Session cost estimates
3. Click **✕** to close

### 4. Manage Documents

From the sidebar:
- **Delete** — Remove document and chunks
- **Re-ingest** — Update document metadata/chunks

---

## API Endpoints

### Document Management

**Upload document:**
```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@document.pdf"
```

**List documents:**
```bash
curl http://localhost:8000/api/documents
```

**Delete document:**
```bash
curl -X DELETE http://localhost:8000/api/documents/{doc_id}
```

### Chat

**Query:**
```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is...?"}'
```

### Health & Status

**Health check:**
```bash
curl http://localhost:8000/api/health
```

**Deployment status:**
```bash
curl http://localhost:8000/api/status
```

**Cost tracking:**
```bash
curl http://localhost:8000/api/costs
```

---

## Troubleshooting

### "Services not initialized" Error

**Problem:** API returns "Services not initialized"  
**Solution:**
1. Check `config/.env` exists
2. Verify all required env vars are set
3. Check logs for MongoDB connection errors
4. Ensure MongoDB cluster is accessible

### Upload Fails

**Problem:** File upload fails with error  
**Solution:**
1. Check file format is PDF, TXT, or DOCX
2. Verify file is not corrupted
3. Check file size (should be reasonable)
4. Check `documents/` folder has write permissions

### Chat Query Fails / "Cannot answer"

**Problem:** Query returns error or guardrail message  
**Solution:**
1. Check system status (health endpoint)
2. Verify embedding API key is valid
3. Verify LLM API key is valid
4. Check MongoDB has documents ingested
5. Check costs/usage limits on API accounts

### "MONGODB_URI is not set" Error

**Problem:** MongoDB connection fails  
**Solution:**
1. Create `config/.env` file
2. Add valid `MONGODB_URI` and `MONGODB_DB_NAME`
3. Test connection with MongoDB Compass
4. Whitelist your IP in MongoDB Atlas Network Access

### Slow Responses

**Problem:** Chat queries take >10 seconds  
**Solution:**
1. Check MongoDB indexes (Atlas → Collections → Indexes)
2. Verify vector index is created (should be automatic)
3. Check network latency to MongoDB/APIs
4. Reduce `top_k` in `config/config.json` to return fewer chunks

### "Embedding API not responding"

**Problem:** Voyage/OpenAI API errors  
**Solution:**
1. Verify API key is correct in `.env`
2. Check API account has credits/quota
3. Check API status page (status.voyageai.com, openai.com status)
4. Try with different embedding provider in `config/config.json`

---

## Environment Variables Reference

| Variable | Required | Purpose | Example |
|----------|----------|---------|---------|
| `MONGODB_URI` | ✓ | MongoDB Atlas connection | `mongodb+srv://user:pass@...` |
| `MONGODB_DB_NAME` | ✓ | Database name | `lda_chatbot` |
| `VOYAGE_API_KEY` | (embedding provider) | Voyage AI embeddings | `pa-...` |
| `OPENAI_API_KEY` | (embedding/LLM) | OpenAI API | `sk-...` |
| `GEMINI_API_KEY` | (LLM provider) | Google Gemini API | `AIza...` |
| `COHERE_API_KEY` | (embedding provider) | Cohere embeddings | `...` |
| `ANTHROPIC_API_KEY` | (optional) | Claude (future) | `sk-ant-...` |

---

## Configuration File Reference

**Location:** `config/config.json`

**Key Settings:**

| Setting | Type | Default | Purpose |
|---------|------|---------|---------|
| `embedding_provider` | string | `voyage` | "voyage", "openai", "cohere" |
| `embedding_model` | string | `voyage-law-2` | Model name for embeddings |
| `llm_provider` | string | `gemini` | "gemini", "openai", "anthropic" |
| `model_name` | string | `gemini-1.5-flash` | LLM model name |
| `chunk_size` | int | 1000 | Tokens per chunk |
| `chunk_overlap` | int | 200 | Overlap between chunks |
| `top_k` | int | 10 | Number of chunks to retrieve |
| `enable_citations` | bool | true | Include citation metadata |
| `enable_vector_search` | bool | true | Use vector search |
| `enable_keyword_search` | bool | true | Use keyword search |
| `temperature` | float | 0.0 | LLM temperature (0=deterministic) |

---

## Project Structure

```
/project
  ├── app.py                          # FastAPI backend
  ├── config/
  │   ├── config.json                # Behavior settings
  │   └── .env                       # Credentials (create this)
  ├── documents/                      # Uploaded files
  │   └── [user uploads here]
  ├── static/
  │   └── index.html                 # Web UI (ChatGPT style)
  ├── src/                            # Existing RAG backend
  │   ├── ingestion/                 # Document processing
  │   ├── storage/                   # MongoDB persistence
  │   ├── retrieval/                 # Semantic search
  │   ├── generation/                # LLM responses
  │   ├── operations/                # Health/cost tracking
  │   └── ...
  ├── CHATBOT_ARCHITECTURE.md        # Detailed architecture docs
  ├── requirements-chatbot.txt       # FastAPI dependencies
  └── README.md                       # This file
```

---

## Next Steps

### Monitor Costs

As you use the chatbot:
- Check the **Costs** tab in the debug panel
- Monitor your API usage in provider dashboards
- Adjust `chunk_size` or `top_k` if costs are high

### Customize Behavior

Edit `config/config.json` to:
- Change embedding model or LLM
- Adjust chunk size and overlap
- Enable/disable keyword search
- Adjust similarity thresholds

### Deploy to Production

For production:
1. Use environment variables in Docker/Kubernetes
2. Enable HTTPS (Nginx reverse proxy)
3. Add authentication (OAuth, JWT)
4. Use MongoDB Atlas backup and monitoring
5. Set up log aggregation
6. Monitor API costs and usage limits

### Extend the UI

The frontend is plain HTML/CSS/JS — easy to customize:
- Add dark mode toggle
- Custom styling/branding
- Advanced filters (date range, document type)
- Multi-turn conversations with history
- Export chat history

---

## Support & Documentation

- **Architecture Details:** See [CHATBOT_ARCHITECTURE.md](./CHATBOT_ARCHITECTURE.md)
- **RAG System Docs:** See `docs/` folder
- **FastAPI Docs:** Run the server and visit http://localhost:8000/docs
- **MongoDB Atlas:** https://www.mongodb.com/docs/atlas/
- **LangChain:** https://python.langchain.com/docs/

---

## License

Same as the parent RAG project.

---

**Questions?** Check the debug panel output and server logs for detailed error messages.
