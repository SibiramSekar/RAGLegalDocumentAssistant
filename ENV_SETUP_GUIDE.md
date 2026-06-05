# RAG Chatbot - Environment Variables Template
# 
# Copy this file to config/.env and fill in your credentials.
# Do NOT commit this file to git (it's in .gitignore).
#
# Instructions:
# 1. Get each API key from the provider's dashboard
# 2. Add the key to the corresponding variable below
# 3. Leave blank any providers you're not using
# 4. The config/config.json determines which provider is used
#

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# REQUIRED: MongoDB Atlas
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# MongoDB Atlas connection string
# Format: mongodb+srv://username:password@cluster-name.mongodb.net/?retryWrites=true&w=majority
# Get from: MongoDB Atlas → Connect → Driver → Python
MONGODB_URI=

# MongoDB database name (will be created if doesn't exist)
# Example: lda_chatbot, rag_chatbot, my_rag_db
MONGODB_DB_NAME=lda_chatbot


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EMBEDDING PROVIDERS (Choose one based on config/config.json embedding_provider)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ⭐ VOYAGE AI (Default - Recommended)
# Get from: https://www.voyageai.com/
# Dashboard → Settings → API Keys
# Key format: pa-xxxxx
VOYAGE_API_KEY=

# OPENAI (For text-embedding-3-small/large)
# Get from: https://platform.openai.com/api-keys
# Key format: sk-xxxxx
OPENAI_API_KEY=

# COHERE (Alternative embedding provider)
# Get from: https://dashboard.cohere.ai/api-keys
# Key format: (long alphanumeric string)
COHERE_API_KEY=


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LLM PROVIDERS (Choose one based on config/config.json llm_provider)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

# ⭐ GOOGLE GEMINI (Default - FREE tier available)
# Get from: https://ai.google.dev/
# Click "Get API Key" → Create new API key
# No credit card required for free tier
# Key format: AIza_xxxxx
GEMINI_API_KEY=

# OPENAI (GPT-4, GPT-4 Turbo)
# Get from: https://platform.openai.com/api-keys
# Requires paid account
# Key format: sk-xxxxx
# OPENAI_API_KEY=  (reuse from embedding section if available)

# ANTHROPIC (Claude models - optional, not yet implemented)
# Get from: https://console.anthropic.com/
# Key format: sk-ant-xxxxx
ANTHROPIC_API_KEY=


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# STEP-BY-STEP SETUP GUIDE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# 1. MONGODB (Required)
#    a) Go to https://www.mongodb.com/cloud/atlas
#    b) Create free cluster (if new account)
#    c) Click "Connect"
#    d) Choose "Drivers"
#    e) Copy connection string
#    f) Replace <username>, <password>, database name
#    g) Paste into MONGODB_URI above
#
# 2. EMBEDDING API (Required - choose ONE)
#    Option A: Voyage AI (Recommended)
#      a) Go to https://www.voyageai.com/
#      b) Sign up (free tier: $50/month credits)
#      c) Go to API Keys
#      d) Copy key (format: pa-xxxxx)
#      e) Paste into VOYAGE_API_KEY above
#    
#    Option B: OpenAI
#      a) Go to https://platform.openai.com/api-keys
#      b) Create new API key
#      c) Paste into OPENAI_API_KEY above
#      d) Change config/config.json: "embedding_provider": "openai"
#    
#    Option C: Cohere
#      a) Go to https://dashboard.cohere.ai/api-keys
#      b) Create new API key
#      c) Paste into COHERE_API_KEY above
#      d) Change config/config.json: "embedding_provider": "cohere"
#
# 3. LLM API (Required - choose ONE)
#    Option A: Google Gemini (Recommended - FREE)
#      a) Go to https://ai.google.dev/
#      b) Click "Get API Key"
#      c) Create new API key
#      d) Copy key (format: AIza_xxxxx)
#      e) Paste into GEMINI_API_KEY above
#      f) No credit card required!
#    
#    Option B: OpenAI
#      a) Go to https://platform.openai.com/api-keys
#      b) Create new API key (or reuse from embedding)
#      c) Paste into OPENAI_API_KEY above
#      d) Change config/config.json: "llm_provider": "openai"
#      e) Requires paid account
#
# 4. VERIFY
#    a) Save this file as config/.env
#    b) Run: python app.py
#    c) Check logs for "Configuration loaded successfully"
#    d) Navigate to http://localhost:8000/ui
#    e) Check "System Status" indicators are all green
#
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
