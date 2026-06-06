/**
 * RAG Chatbot — Frontend Application Logic
 *
 * Bug fixes applied vs original index.html:
 *
 * 1. API_BASE changed from hardcoded 'http://localhost:8000/api' to
 *    relative '/api' — works correctly regardless of host/port.
 *
 * 2. canSend() no longer requires documents to be loaded before enabling
 *    input. Documents are nice-to-have context; the user can always chat.
 *    The input is only locked during an in-flight request (isLoading).
 *
 * 3. Input is a <textarea> (see index.html). Auto-resize on input is
 *    implemented here. Shift+Enter = newline; Enter = send.
 *
 * 4. Input is enabled immediately on DOMContentLoaded so the user can
 *    type while health/docs load in the background.
 *
 * 5. After a failed request the send button is always re-enabled.
 *
 * 6. Input auto-focuses on load.
 */

'use strict';

// ─────────────────── API CONFIGURATION ───────────────────
/**
 * Use a relative URL so the frontend works on any host/port.
 * The FastAPI backend serves /api/* from the same origin as /ui/*.
 */
const API_BASE = '/api';

// ─────────────────── APPLICATION STATE ───────────────────
const appState = {
    documents: [],
    messages: [],
    health: null,
    costs: null,
    isLoading: false,
};

// ─────────────────── INIT ───────────────────
document.addEventListener('DOMContentLoaded', () => {
    initializeEventListeners();
    enableInput(); // Enable immediately — do not wait for health check
    loadDocuments();
    checkHealth();
    loadCosts();
    setInterval(checkHealth, 30_000);

    // Auto-focus input
    document.getElementById('messageInput').focus();
});

// ─────────────────── EVENT LISTENERS ───────────────────
function initializeEventListeners() {
    // ── File upload ──────────────────────────────────────
    const uploadArea = document.getElementById('uploadArea');
    const fileInput  = document.getElementById('fileInput');

    uploadArea.addEventListener('click', () => fileInput.click());

    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        handleFileUpload(e.dataTransfer.files);
    });

    fileInput.addEventListener('change', (e) => {
        handleFileUpload(e.target.files);
        fileInput.value = ''; // allow re-uploading same file
    });

    // ── Chat ─────────────────────────────────────────────
    const messageInput = document.getElementById('messageInput');
    const sendBtn      = document.getElementById('sendBtn');

    /**
     * Enter = send message.
     * Shift+Enter = insert newline (textarea default behaviour).
     */
    messageInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    sendBtn.addEventListener('click', sendMessage);

    /**
     * Auto-resize the textarea as the user types.
     * Capped by max-height in CSS (120px).
     */
    messageInput.addEventListener('input', autoResizeTextarea);

    // ── Debug panel ──────────────────────────────────────
    document.getElementById('debugToggleBtn').addEventListener('click', () => {
        document.getElementById('debugPanel').classList.toggle('visible');
    });

    document.getElementById('closeDebugBtn').addEventListener('click', () => {
        document.getElementById('debugPanel').classList.remove('visible');
    });
}

// ─────────────────── INPUT STATE ───────────────────
/**
 * Enable the chat input and send button.
 * Called immediately on DOMContentLoaded.
 */
function enableInput() {
    document.getElementById('messageInput').disabled = false;
    document.getElementById('sendBtn').disabled      = false;
}

/**
 * Lock/unlock input during a request.
 * @param {boolean} locked
 */
function setInputLocked(locked) {
    document.getElementById('messageInput').disabled = locked;
    document.getElementById('sendBtn').disabled      = locked;
}

/** Auto-resize textarea to fit content, up to CSS max-height. */
function autoResizeTextarea() {
    const ta = document.getElementById('messageInput');
    ta.style.height = 'auto';
    ta.style.height = ta.scrollHeight + 'px';
}

// ─────────────────── DOCUMENT MANAGEMENT ───────────────────
/**
 * Upload one or more files to the backend ingestion pipeline.
 * @param {FileList} files
 */
async function handleFileUpload(files) {
    for (const file of files) {
        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch(`${API_BASE}/documents/upload`, {
                method: 'POST',
                body: formData,
            });

            if (!response.ok) {
                const errBody = await response.text();
                throw new Error(`Upload failed (${response.status}): ${errBody}`);
            }

            const result = await response.json();
            console.info('Upload successful:', result);
            loadDocuments();
            addChatMessage('assistant', `✅ Document "${result.filename}" uploaded successfully (${result.chunks} chunks).`);
        } catch (error) {
            console.error('Upload error:', error);
            addChatMessage('assistant', `❌ Failed to upload ${file.name}: ${error.message}`);
        }
    }
}

/** Fetch and render the list of ingested documents. */
async function loadDocuments() {
    try {
        const response = await fetch(`${API_BASE}/documents`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        appState.documents = await response.json();
        renderDocuments();
    } catch (error) {
        console.error('Error loading documents:', error);
    }
}

/** Render the document list in the sidebar. */
function renderDocuments() {
    const list = document.getElementById('documentsList');
    if (appState.documents.length === 0) {
        list.innerHTML = '<p style="color: #999; font-size: 12px;">No documents uploaded yet</p>';
        return;
    }

    list.innerHTML = appState.documents.map(doc => `
        <div class="document-item">
            <div class="document-name">📄 ${escapeHtml(doc.filename)}</div>
            <div class="document-meta">${doc.chunks} chunks • ${new Date(doc.uploaded_at).toLocaleDateString()}</div>
            <div class="document-actions">
                <button class="btn-small danger" onclick="deleteDocument('${escapeHtml(doc.document_id)}')">Delete</button>
                <button class="btn-small" onclick="reingestDocument('${escapeHtml(doc.document_id)}')">Re-ingest</button>
            </div>
        </div>
    `).join('');
}

/**
 * Delete a document and its chunks.
 * @param {string} docId
 */
async function deleteDocument(docId) {
    if (!confirm('Delete this document and all its chunks?')) return;
    try {
        const response = await fetch(`${API_BASE}/documents/${docId}`, {
            method: 'DELETE',
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        loadDocuments();
        addChatMessage('assistant', '✅ Document deleted.');
    } catch (error) {
        console.error('Delete error:', error);
        addChatMessage('assistant', `❌ Delete failed: ${error.message}`);
    }
}

/**
 * Placeholder for re-ingestion — requires backend support.
 * @param {string} docId
 */
function reingestDocument(docId) {
    addChatMessage('assistant', '⏳ Re-ingestion is not yet implemented on the backend.');
    console.log('Re-ingest requested for:', docId);
}

// ─────────────────── CHAT ───────────────────
/** Send the current input value as a chat message. */
async function sendMessage() {
    const input   = document.getElementById('messageInput');
    const message = input.value.trim();

    if (!message || appState.isLoading) return;

    // Clear input and reset height
    input.value = '';
    input.style.height = 'auto';

    addChatMessage('user', message);

    // Lock UI during request
    appState.isLoading = true;
    setInputLocked(true);

    // Show typing indicator
    const typingId  = 'typing-' + Date.now();
    const chatArea  = document.getElementById('chatArea');

    const typingEl  = document.createElement('div');
    typingEl.className = 'message assistant';
    typingEl.id        = typingId;
    typingEl.innerHTML = `
        <div class="typing-indicator">
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
            <div class="typing-dot"></div>
        </div>
    `;
    chatArea.appendChild(typingEl);
    scrollToBottom();

    try {
        const response = await fetch(`${API_BASE}/chat`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ query: message }),
        });

        if (!response.ok) {
            const errBody = await response.text();
            throw new Error(`Query failed (${response.status}): ${errBody}`);
        }

        const result = await response.json();

        // Remove typing indicator
        document.getElementById(typingId)?.remove();

        // Build response text with sources
        let responseText = result.answer;
        if (result.sources && result.sources.length > 0) {
            responseText += '\n\n📚 Sources: ' + result.sources.join(', ');
        }
        addChatMessage('assistant', responseText);

        // Update debug panel
        updateDebugInfo(message, result);

        // Refresh cost display
        loadCosts();
    } catch (error) {
        console.error('Chat error:', error);
        document.getElementById(typingId)?.remove();
        addChatMessage('assistant', `❌ Error: ${error.message}`);
    } finally {
        appState.isLoading = false;
        setInputLocked(false);  // always re-enable, even on error
        input.focus();
        scrollToBottom();
    }
}

/**
 * Append a message bubble to the chat area.
 * @param {'user'|'assistant'} role
 * @param {string} text
 */
function addChatMessage(role, text) {
    const chatArea = document.getElementById('chatArea');

    // Remove empty-state placeholder on first message
    const emptyState = chatArea.querySelector('.empty-state');
    if (emptyState) emptyState.remove();

    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${role}`;
    messageDiv.innerHTML = `<div class="message-content">${escapeHtml(text)}</div>`;
    chatArea.appendChild(messageDiv);

    appState.messages.push({ role, text, timestamp: new Date() });
    scrollToBottom();
}

/** Scroll the chat area to the bottom. */
function scrollToBottom() {
    const chatArea = document.getElementById('chatArea');
    chatArea.scrollTop = chatArea.scrollHeight;
}

// ─────────────────── HEALTH & STATUS ───────────────────
/** Poll the backend health endpoint and update status indicators. */
async function checkHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        appState.health = await response.json();
        renderHealth();
    } catch (error) {
        console.error('Health check error:', error);
        // Render all indicators as failed
        renderHealth();
    }
}

/** Update the three status dot indicators in the sidebar. */
function renderHealth() {
    const indicators = document.querySelectorAll('.status-indicator');
    const health     = appState.health || {};

    // Remove the pulsing "loading" state once we have a result
    indicators[0].className = 'status-indicator' + (health.mongodb        ? ' ok' : '');
    indicators[1].className = 'status-indicator' + (health.embedding_api  ? ' ok' : '');
    indicators[2].className = 'status-indicator' + (health.llm_api        ? ' ok' : '');
}

/** Fetch and display cost tracking data in the debug panel. */
async function loadCosts() {
    try {
        const response = await fetch(`${API_BASE}/costs`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        appState.costs = await response.json();
        document.getElementById('debugCosts').textContent =
            JSON.stringify(appState.costs, null, 2);
    } catch (error) {
        console.error('Cost fetch error:', error);
    }
}

// ─────────────────── DEBUG ───────────────────
/**
 * Populate the debug panel with retrieval/generation info.
 * @param {string} query
 * @param {Object} result
 */
function updateDebugInfo(query, result) {
    const retrievalInfo = {
        query,
        sources:          result.sources,
        response_time_ms: result.response_time_ms,
        fallback_used:    result.fallback_used,
    };
    document.getElementById('debugRetrieval').textContent =
        JSON.stringify(retrievalInfo, null, 2);
    document.getElementById('debugGeneration').textContent =
        JSON.stringify({
            model:       'See server logs',
            tokens_used: result.tokens_used ?? 'N/A',
        }, null, 2);
}

// ─────────────────── UTILITIES ───────────────────
/**
 * Safely escape HTML special characters to prevent XSS.
 * @param {string} text
 * @returns {string}
 */
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
