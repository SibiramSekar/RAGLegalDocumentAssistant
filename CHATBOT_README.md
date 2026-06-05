# 🤖 RAG Chatbot - ChatGPT-Style Web Interface

A production-ready ChatGPT-style web interface for your existing RAG (Retrieval-Augmented Generation) system.

**Built on top of:** `src/ingestion`, `src/retrieval`, `src/generation`, `src/storage`, `src/operations`

---

## ✨ Features

### Core Functionality
- 📤 **Upload & Ingest Documents** — PDF, TXT, DOCX files
- 💬 **Chat Interface** — Ask questions about your documents
- 🔍 **Semantic Search** — Vector + keyword search via MongoDB Atlas
- 🤖 **LLM Response Generation** — With citations and sources
- 📊 **Debug Panel** — Inspect retrieval and generation details

### System Monitoring
- 🏥 **Health Checks** — MongoDB, Embedding API, LLM API status
- 💰 **Cost Tracking** — Monitor API usage and expenses
- 📈 **Metrics** — Request counts, response times, token usage
- ⚙️ **Deployment Status** — Pre-flight checks for production

### Integrations
- **Embedding Providers:** Voyage AI (default), OpenAI, Cohere
- **LLM Providers:** Google Gemini (default, free), OpenAI, Anthropic
- **Vector Database:** MongoDB Atlas with Vector Search
- **Document Formats:** PDF, TXT, DOCX

---

## 🚀 Quick Start (5 minutes)

### 1. Prerequisites

- Python 3.10+
- MongoDB Atlas (free tier OK)
- One embedding API key (Voyage AI free, recommended)
- One LLM API key (Gemini free tier, recommended)

### 2. Setup

```bash
# Install FastAPI dependencies
pip install fastapi uvicorn python-multipart

# Create config/.env with your credentials
cat > config/.env << 'EOF'
MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/lda_chatbot?retryWrites=true&w=majority
MONGODB_DB_NAME=lda_chatbot
VOYAGE_API_KEY=pa-your-key
GEMINI_API_KEY=AIza-your-key
EOF

# Verify config/config.json uses your providers
cat config/config.json  # Should have embedding_provider: "voyage" and llm_provider: "gemini"
```

### 3. Run

```bash
python app.py
```

Open browser: **http://localhost:8000/ui**

### 4. Test

1. Click upload area, select a PDF/TXT file
2. Wait for "✅ Document uploaded"
3. Type a question
4. Click Send
5. See answer with sources!

---

## 📁 Project Structure

```
/project
├── app.py                              # FastAPI backend (main server)
│
├── static/
│   └── index.html                     # ChatGPT-style web UI
│
├── documents/                          # User uploads go here
│   └── (your PDFs, TXTs, DOCXs)
│
├── config/
│   ├── config.json                    # Behavior settings (providers, chunk size, etc.)
│   ├── .env.template                  # Environment variable template
│   └── .env                           # Your credentials (create from template)
│
├── src/                                # Existing RAG backend
│   ├── core/config.py                 # Config loading
│   ├── ingestion/                     # Document processing pipeline
│   ├── storage/                       # MongoDB persistence
│   ├── retrieval/                     # Semantic search
│   ├── generation/                    # LLM response generation
│   ├── operations/                    # Health checks, cost tracking
│   └── ...
│
├── CHATBOT_ARCHITECTURE.md            # Detailed technical docs
├── CHATBOT_QUICKSTART.md              # Setup & usage guide
├── ENVIRONMENT_VARIABLES.md           # Credentials reference
├── ENV_SETUP_GUIDE.md                 # Step-by-step setup
│
└── requirements-chatbot.txt            # FastAPI dependencies
```

---

## 🔑 Environment Variables

**7 total** (2 required, 5 API keys):

### Required
- `MONGODB_URI` — MongoDB Atlas connection
- `MONGODB_DB_NAME` — Database name

### Choose Embedding Provider (1+)
- `VOYAGE_API_KEY` — **Recommended** (free $50/month)
- `OPENAI_API_KEY` — Alternative
- `COHERE_API_KEY` — Alternative

### Choose LLM Provider (1+)
- `GEMINI_API_KEY` — **Recommended** (free, no credit card)
- `OPENAI_API_KEY` — Alternative
- `ANTHROPIC_API_KEY` — Optional (future)

**See:** [ENVIRONMENT_VARIABLES.md](./ENVIRONMENT_VARIABLES.md) for detailed setup instructions.

---

## 🏗️ Architecture

### Data Flow

```
User Upload
    ↓
Document Upload Endpoint
    ↓
IngestionPipeline.run()
├─ Parse document
├─ Clean text
├─ Split chunks
├─ Generate embeddings (Voyage/OpenAI/Cohere)
└─ Return ChunkPayload list
    ↓
StorageService.store_document()
    ↓
MongoDB Atlas (documents + chunks collections)


User Query
    ↓
Chat Endpoint
    ↓
GenerationService.generate()
├─ RetrievalService.retrieve()
│  ├─ Embed query
│  ├─ Vector search (MongoDB Atlas)
│  ├─ Keyword search (optional)
│  ├─ Rank results
│  └─ Return RetrievalContext
├─ Build prompt
├─ Call LLM (Gemini/OpenAI)
├─ Extract citations
└─ Return GenerationResult
    ↓
Frontend (display answer + sources)
```

### Backend Endpoints

**API Base:** `http://localhost:8000/api`

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/documents/upload` | POST | Upload file & ingest |
| `/documents` | GET | List documents |
| `/documents/{id}` | DELETE | Delete document |
| `/chat` | POST | Chat query |
| `/health` | GET | System health |
| `/status` | GET | Deployment status |
| `/costs` | GET | Cost tracking |
| `/debug/query` | POST | Debug retrieval |

**Frontend:** http://localhost:8000/ui (serves `static/index.html`)

---

## 🎮 User Guide

### Uploading Documents

1. Click the **📄 upload area** (or drag-and-drop)
2. Select PDF, TXT, or DOCX file
3. Metadata is optional (jurisdiction, tags, etc.)
4. Wait for "✅ Document uploaded"
5. Document appears in sidebar with chunk count

### Asking Questions

1. Type question in **message input box**
2. Click **Send** or press **Enter**
3. The system will:
   - Generate query embedding
   - Search for relevant chunks
   - Rank by relevance
   - Generate answer via LLM
   - Extract citations
4. View answer with **sources** listed below

### Debug Panel

Click **🐛 Debug Panel** button to inspect:

- **Retrieval:** Search results, context, similarity scores
- **Generation:** Prompt sent, model, tokens used, response time
- **Costs:** Session cost estimates and API usage

### Managing Documents

From sidebar:
- **Delete** — Remove document and chunks from MongoDB
- **Re-ingest** — Update document metadata

---

## 🛠️ Configuration

### `config/config.json`

Behavioral settings:

```json
{
  "embedding_provider": "voyage",        // or "openai", "cohere"
  "embedding_model": "voyage-law-2",
  "embedding_dimensions": 1024,
  "llm_provider": "gemini",              // or "openai", "anthropic"
  "model_name": "gemini-1.5-flash",
  "chunk_size": 1000,                    // tokens per chunk
  "chunk_overlap": 200,                  // overlap between chunks
  "top_k": 10,                           // chunks to retrieve
  "temperature": 0.0,                    // LLM creativity (0=deterministic)
  "enable_vector_search": true,
  "enable_keyword_search": true,
  "enable_citations": true
}
```

### `config/.env`

Credentials (create from `config/.env.template`):

```env
MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/lda_chatbot
MONGODB_DB_NAME=lda_chatbot
VOYAGE_API_KEY=pa-your-key
GEMINI_API_KEY=AIza-your-key
```

---

## 🚨 Troubleshooting

### "Services not initialized"
- Verify `config/.env` exists with MONGODB_URI and MONGODB_DB_NAME
- Check logs for MongoDB connection errors
- Ensure MongoDB cluster is accessible from your network

### Upload fails
- Check file format (PDF, TXT, DOCX)
- Verify file is not corrupted
- Check `documents/` folder has write permissions

### Chat returns "Cannot answer"
- Check system status (should be all green)
- Verify API keys are valid in `.env`
- Ensure documents are uploaded and ingested
- Check API account quotas/credits

### Slow responses
- Check MongoDB indexes (should be created automatically)
- Reduce `top_k` in config.json
- Check network latency to MongoDB and APIs
- Monitor API rate limits

### Cost explosion
- Check `/api/costs` endpoint
- Set usage limits in API provider dashboards
- Reduce `chunk_size` to fewer tokens
- Use cheaper models (Gemini < OpenAI)

**Full troubleshooting:** See [CHATBOT_QUICKSTART.md](./CHATBOT_QUICKSTART.md#troubleshooting)

---

## 📚 Documentation

| Document | Purpose |
|----------|---------|
| [CHATBOT_ARCHITECTURE.md](./CHATBOT_ARCHITECTURE.md) | Detailed technical architecture |
| [CHATBOT_QUICKSTART.md](./CHATBOT_QUICKSTART.md) | Complete setup & usage guide |
| [ENVIRONMENT_VARIABLES.md](./ENVIRONMENT_VARIABLES.md) | Credentials reference |
| [ENV_SETUP_GUIDE.md](./ENV_SETUP_GUIDE.md) | Step-by-step setup instructions |

---

## 💰 Cost Estimates (Monthly)

**Using Free/Cheap Options:**
- MongoDB Atlas: Free (0-512 MB)
- Voyage AI: Free tier $50/month credits
- Gemini: Free (15 req/min, unlimited)
- **Total: Free**

**Using Production Options:**
- MongoDB Atlas: ~$10-100 (depends on data)
- Voyage: ~$50-200 (depends on embeddings)
- OpenAI GPT-4: ~$100-500 (depends on usage)
- **Total: ~$160-800+**

**Monitor costs:**
```bash
curl http://localhost:8000/api/costs
```

---

## 🔒 Security

### Best Practices
1. ✓ Never commit `.env` (it's in `.gitignore`)
2. ✓ Use `.env.template` for sharing configuration
3. ✓ Rotate API keys regularly
4. ✓ Use different keys per environment (dev/prod)
5. ✓ Monitor API usage for unusual activity

### Production Deployment
- Use Docker/Kubernetes environment secrets
- Enable HTTPS (Nginx reverse proxy)
- Add authentication (OAuth, JWT)
- Set up monitoring and alerting
- Use MongoDB Atlas backup and restore
- Enable API rate limiting

---

## 🎯 Next Steps

### 1. Get Started
- [ ] Follow [CHATBOT_QUICKSTART.md](./CHATBOT_QUICKSTART.md)
- [ ] Create `config/.env` with your API keys
- [ ] Run `python app.py`
- [ ] Open http://localhost:8000/ui

### 2. Test
- [ ] Upload a sample document
- [ ] Ask a question
- [ ] View debug panel
- [ ] Check costs

### 3. Customize
- [ ] Edit `config/config.json` to change providers
- [ ] Modify `static/index.html` for styling
- [ ] Add custom metadata fields for documents
- [ ] Adjust chunk size and retrieval settings

### 4. Deploy
- [ ] Set up MongoDB Atlas backup
- [ ] Create Docker image
- [ ] Deploy to cloud (AWS, GCP, Azure)
- [ ] Set up monitoring and alerts

---

## 🤝 Contributing

This is built on your existing RAG system. To extend:

1. **New Features:** Add endpoints in `app.py`
2. **Frontend:** Modify `static/index.html`
3. **RAG Logic:** Modify `src/` modules (don't duplicate)

---

## 📞 Support

- **Architecture:** [CHATBOT_ARCHITECTURE.md](./CHATBOT_ARCHITECTURE.md)
- **Setup:** [CHATBOT_QUICKSTART.md](./CHATBOT_QUICKSTART.md)
- **Credentials:** [ENVIRONMENT_VARIABLES.md](./ENVIRONMENT_VARIABLES.md)
- **FastAPI Docs:** Run server → http://localhost:8000/docs

---

## 📄 License

Same as parent RAG project.

---

## 🎉 You're Ready!

1. Create `config/.env` with your API keys
2. Run `python app.py`
3. Open http://localhost:8000/ui
4. Upload a document and start chatting!

**Questions?** Check the debug panel for detailed pipeline information.
