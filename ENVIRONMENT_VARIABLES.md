# RAG System - Complete Environment Variables Reference

## Summary

The RAG system uses **7 environment variables** (2 required, 5 API keys).

---

## Required Variables

### 1. `MONGODB_URI` (Required)

**Type:** String  
**Used by:** `src/storage/mongodb.py`  
**Format:** `mongodb+srv://username:password@cluster.mongodb.net/?retryWrites=true&w=majority`  
**Purpose:** Connect to MongoDB Atlas database  

**How to get:**
1. Go to https://www.mongodb.com/cloud/atlas
2. Create a cluster (free tier available)
3. Click "Connect" → "Drivers" → "Python"
4. Copy connection string
5. Replace `<username>` with your user
6. Replace `<password>` with your password
7. Add database name after `/` (e.g., `/lda_chatbot`)

**Example:**
```env
MONGODB_URI=mongodb+srv://myuser:mypass@cluster0.xxxxx.mongodb.net/lda_chatbot?retryWrites=true&w=majority
```

**Validation:**
- Must start with `mongodb+srv://` or `mongodb://`
- Must contain username and password
- Connection is tested at startup
- App fails to start if invalid

---

### 2. `MONGODB_DB_NAME` (Required)

**Type:** String  
**Used by:** `src/storage/mongodb.py`  
**Purpose:** Specify database name within MongoDB cluster  

**Example:**
```env
MONGODB_DB_NAME=lda_chatbot
```

**Note:** Database is created automatically if it doesn't exist

---

## Embedding Provider API Keys (Choose 1+)

### 3. `VOYAGE_API_KEY` (Recommended)

**Type:** String  
**Used by:** `src/ingestion/embedder.py`  
**Provider:** Voyage AI (https://www.voyageai.com)  
**Format:** `pa-xxxxxxxxxxxxxxxxxx`  
**Config:** Set `embedding_provider: "voyage"` in `config/config.json`  
**Model:** `voyage-law-2` (1024 dimensions)  

**Pricing:**
- Free tier: $50/month credits
- Production: $0.12 per 1M tokens

**How to get:**
1. Go to https://www.voyageai.com/
2. Sign up (no credit card for free tier)
3. Dashboard → API Keys
4. Copy key (format: `pa-...`)

**Example:**
```env
VOYAGE_API_KEY=pa-your-voyage-key-here
```

---

### 4. `OPENAI_API_KEY` (Alternative)

**Type:** String  
**Used by:** 
- `src/ingestion/embedder.py` (for embeddings)
- `src/generation/providers/openai.py` (for LLM)
**Provider:** OpenAI (https://platform.openai.com)  
**Format:** `sk-xxxxxxxxxxxxxxxxxx`  
**Config:** Set `embedding_provider: "openai"` or `llm_provider: "openai"` in `config/config.json`  

**Models Available:**
- Embedding: `text-embedding-3-small`, `text-embedding-3-large`
- LLM: `gpt-4`, `gpt-4-turbo`, `gpt-4o`

**Pricing:**
- text-embedding-3-small: $0.02 per 1M tokens
- text-embedding-3-large: $0.13 per 1M tokens
- gpt-4o: $5.00/$15.00 per 1M tokens (input/output)

**How to get:**
1. Go to https://platform.openai.com/api-keys
2. Sign up (requires paid account)
3. Create API key
4. Copy key

**Example:**
```env
OPENAI_API_KEY=sk-your-openai-key-here
```

---

### 5. `COHERE_API_KEY` (Alternative)

**Type:** String  
**Used by:** `src/ingestion/embedder.py`  
**Provider:** Cohere (https://cohere.ai)  
**Format:** Alphanumeric string  
**Config:** Set `embedding_provider: "cohere"` in `config/config.json`  
**Model:** `embed-english-v3.0` (1024 dimensions)  

**Pricing:**
- Free tier: Limited requests
- Production: $0.10 per 1M tokens

**How to get:**
1. Go to https://dashboard.cohere.ai/api-keys
2. Sign up
3. Create API key
4. Copy key

**Example:**
```env
COHERE_API_KEY=your-cohere-key-here
```

---

## LLM Provider API Keys (Choose 1+)

### 6. `GEMINI_API_KEY` (Recommended - FREE)

**Type:** String  
**Used by:** `src/generation/providers/gemini.py`  
**Provider:** Google Gemini (https://ai.google.dev)  
**Format:** `AIza_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`  
**Config:** Set `llm_provider: "gemini"` in `config/config.json`  
**Model:** `gemini-1.5-flash` (default, free tier)  

**Pricing:**
- Free tier: 15 requests per minute, unlimited (no credit card)
- Production: $0.075/$0.30 per 1M tokens (input/output)

**How to get:**
1. Go to https://ai.google.dev/
2. Click "Get API Key"
3. Create new API key
4. Copy key
5. **No credit card required for free tier**

**Example:**
```env
GEMINI_API_KEY=AIza_your_gemini_key_here
```

**Note:** This is the easiest option to get started — completely free tier available.

---

### 7. `ANTHROPIC_API_KEY` (Optional - Future)

**Type:** String  
**Used by:** (Not yet implemented)  
**Provider:** Anthropic (https://console.anthropic.com)  
**Format:** `sk-ant-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`  
**Config:** Set `llm_provider: "anthropic"` in `config/config.json`  
**Model:** `claude-3-haiku`, `claude-3-sonnet`, `claude-3-opus`  

**Status:** Currently prepared but not implemented in generation provider factory.

**How to get:**
1. Go to https://console.anthropic.com/
2. Sign up
3. Create API key
4. Copy key

**Example:**
```env
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key-here
```

---

## Configuration

### Location: `config/.env`

```bash
# Copy the template
cp config/.env.template config/.env

# Edit with your keys
nano config/.env  # or your favorite editor
```

### What Gets Loaded

```python
# From src/core/config.py load_config()
config = AppConfig(
    ...
    voyage_api_key=os.getenv("VOYAGE_API_KEY"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
    gemini_api_key=os.getenv("GEMINI_API_KEY"),
    cohere_api_key=os.getenv("COHERE_API_KEY"),
    mongodb_uri=os.getenv("MONGODB_URI"),
    mongodb_db_name=os.getenv("MONGODB_DB_NAME"),
)
```

---

## Configuration File: `config/config.json`

Controls which provider is used:

```json
{
  "embedding_provider": "voyage",  // or "openai", "cohere"
  "embedding_model": "voyage-law-2",
  "embedding_dimensions": 1024,
  "llm_provider": "gemini",  // or "openai", "anthropic"
  "model_name": "gemini-1.5-flash",
  "temperature": 0.0,
  "chunk_size": 1000,
  "top_k": 10,
  ...
}
```

---

## Minimal Working Setup

**Cheapest/Easiest:**

```env
# MongoDB (required)
MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/lda_chatbot?retryWrites=true&w=majority
MONGODB_DB_NAME=lda_chatbot

# Embedding (Voyage - free tier)
VOYAGE_API_KEY=pa-your-key

# LLM (Gemini - free tier, no credit card)
GEMINI_API_KEY=AIza-your-key
```

**Cost:** Free (MongoDB, Voyage $50/month credits, Gemini free tier)

---

## Advanced Setup

**Multi-Provider Example:**

```env
# MongoDB
MONGODB_URI=mongodb+srv://user:pass@cluster.mongodb.net/lda_chatbot?retryWrites=true&w=majority
MONGODB_DB_NAME=lda_chatbot

# Multiple embedding options
VOYAGE_API_KEY=pa-your-key
OPENAI_API_KEY=sk-your-key
COHERE_API_KEY=your-key

# Multiple LLM options
GEMINI_API_KEY=AIza-your-key
OPENAI_API_KEY=sk-your-key  (same as above if using OpenAI)
ANTHROPIC_API_KEY=sk-ant-your-key
```

Switch providers by editing `config/config.json`:
```json
{
  "embedding_provider": "openai",  // ← change here
  "llm_provider": "openai"          // ← change here
}
```

---

## Validation

### At Startup

The app validates:

1. **MongoDB connection** — tries to connect
2. **API keys** — checks they exist in config
3. **Credentials validity** — health check on each API

Check logs:

```bash
# Good
✓ Configuration loaded successfully
✓ MongoDB client initialized
✓ Embedding API (Voyage) health check: OK
✓ LLM API (Gemini) health check: OK

# Bad
✗ MONGODB_URI is not set
✗ Embedding API health check failed: 401 Unauthorized
✗ LLM API health check failed: Invalid API key
```

### Via API

```bash
# Check health
curl http://localhost:8000/api/health

# Check deployment status
curl http://localhost:8000/api/status
```

---

## Missing or Invalid Keys

### Behavior

- **MongoDB missing:** App crashes at startup
- **Embedding API missing:** Ingestion fails, chat returns error
- **LLM API missing:** Chat returns error or fallback response
- **Invalid key:** Health check fails, friendly error message shown in UI

### Solutions

1. Double-check key format (starts with `sk-`, `pa-`, `AIza-`, etc.)
2. Verify key is in `config/.env` (not `config.json`)
3. Check key hasn't expired or been revoked
4. Test API key directly with provider's API

---

## Security

### Best Practices

1. **Never commit `.env` file** — it's in `.gitignore`
2. **Use `.env.template`** — share this instead with placeholders
3. **Rotate keys regularly** — especially in production
4. **Use different keys per environment** — dev vs. production
5. **Monitor API usage** — check provider dashboards for unexpected charges
6. **Set rate limits** — on provider accounts if available

### In Production

- Use environment variable management (Docker secrets, Kubernetes ConfigMaps)
- Use IAM roles instead of explicit keys where possible
- Monitor API costs and set billing alerts
- Use separate API keys for different services
- Store keys in secure vault (HashiCorp Vault, AWS Secrets Manager, etc.)

---

## Troubleshooting

### "MONGODB_URI is not set"

**Solution:**
1. Create `config/.env`
2. Add: `MONGODB_URI=mongodb+srv://...`
3. Restart app

### "Embedding API (Voyage) health check: FAILED"

**Solution:**
1. Check `VOYAGE_API_KEY` is correct
2. Check Voyage account has credits
3. Check key hasn't been revoked
4. Try alternate embedding provider

### "LLM API (Gemini) health check: FAILED"

**Solution:**
1. Check `GEMINI_API_KEY` is correct
2. Check Gemini quota (free tier: 15 req/min)
3. Check key hasn't been revoked
4. Try alternate LLM provider

### Cost Explosion

**Prevention:**
1. Set usage limits in provider dashboards
2. Monitor `/api/costs` endpoint
3. Adjust `chunk_size` and `top_k` if embedding/LLM costs are high
4. Use cheaper models (Gemini free > GPT-4)

---

## Summary Table

| Variable | Required | Default Provider | Free Tier | Link |
|----------|----------|------------------|-----------|------|
| `MONGODB_URI` | ✓ | N/A | ✓ | https://mongodb.com/atlas |
| `MONGODB_DB_NAME` | ✓ | N/A | ✓ | N/A |
| `VOYAGE_API_KEY` | (Embedding) | ✓ | ✓ $50/mo | https://voyageai.com |
| `OPENAI_API_KEY` | (Embedding/LLM) | ✗ | ✗ | https://openai.com |
| `COHERE_API_KEY` | (Embedding) | ✗ | (limited) | https://cohere.ai |
| `GEMINI_API_KEY` | (LLM) | ✓ | ✓ | https://ai.google.dev |
| `ANTHROPIC_API_KEY` | (LLM) | ✗ | (limited) | https://anthropic.com |

---

## Next Steps

1. **Create `config/.env`** with your credentials
2. **Run `python app.py`** to start the server
3. **Open http://localhost:8000/ui** in browser
4. **Upload a test document** to verify ingestion works
5. **Ask a question** to verify retrieval + generation works
6. **Check `/api/health` and `/api/costs`** for monitoring
