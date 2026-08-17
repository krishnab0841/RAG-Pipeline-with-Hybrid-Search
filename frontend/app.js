document.addEventListener('DOMContentLoaded', () => {
    // API Configuration
    const API_BASE_URL = window.location.origin.includes('localhost') || window.location.origin.includes('127.0.0.1')
        ? window.location.origin
        : 'http://localhost:8000'; // Default to localhost:8000 if opened directly

    // DOM Elements
    const elements = {
        dropZone: document.getElementById('drop-zone'),
        fileInput: document.getElementById('file-input'),
        browseBtn: document.getElementById('browse-btn'),
        uploadStatus: document.getElementById('upload-status'),
        documentsList: document.getElementById('documents-list'),
        docCount: document.getElementById('doc-count'),
        statusDot: document.getElementById('status-dot'),
        statusText: document.getElementById('status-text'),
        chatMessages: document.getElementById('chat-messages'),
        queryForm: document.getElementById('query-form'),
        queryInput: document.getElementById('query-input'),
        submitBtn: document.getElementById('submit-btn')
    };

    // State
    let isUploading = false;
    let isQuerying = false;

    // Initialization
    checkHealth();
    fetchDocuments();

    // ----------------------------------------------------------------------
    // API Calls
    // ----------------------------------------------------------------------

    async function checkHealth() {
        try {
            const response = await fetch(`${API_BASE_URL}/health`);
            if (response.ok) {
                elements.statusDot.className = 'status-dot healthy';
                elements.statusText.textContent = 'System Online';
            } else {
                elements.statusDot.className = 'status-dot error';
                elements.statusText.textContent = 'System Error';
            }
        } catch (error) {
            elements.statusDot.className = 'status-dot error';
            elements.statusText.textContent = 'API Offline';
            console.error('Health check failed:', error);
        }
    }

    async function fetchDocuments() {
        try {
            const response = await fetch(`${API_BASE_URL}/documents`);
            if (!response.ok) throw new Error('Failed to fetch documents');
            
            const data = await response.json();
            renderDocuments(data.documents);
        } catch (error) {
            console.error('Error fetching documents:', error);
            elements.documentsList.innerHTML = `<div class="empty-state">Error loading documents</div>`;
        }
    }

    async function deleteDocument(docId) {
        if (!confirm('Are you sure you want to delete this document?')) return;
        
        try {
            const response = await fetch(`${API_BASE_URL}/documents/${docId}`, {
                method: 'DELETE'
            });
            
            if (!response.ok) throw new Error('Failed to delete document');
            
            fetchDocuments();
        } catch (error) {
            console.error('Error deleting document:', error);
            alert('Failed to delete document');
        }
    }

    async function uploadFiles(files) {
        if (files.length === 0 || isUploading) return;
        
        const formData = new FormData();
        Array.from(files).forEach(file => {
            formData.append('files', file);
        });

        isUploading = true;
        elements.uploadStatus.hidden = false;
        elements.uploadStatus.className = 'upload-status loading';
        elements.uploadStatus.textContent = 'Uploading and processing documents...';

        try {
            const response = await fetch(`${API_BASE_URL}/documents/upload`, {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (response.ok) {
                elements.uploadStatus.className = 'upload-status success';
                elements.uploadStatus.textContent = `Successfully processed ${data.successful_uploads} documents.`;
                fetchDocuments();
            } else {
                elements.uploadStatus.className = 'upload-status error';
                elements.uploadStatus.textContent = data.detail || 'Upload failed.';
            }
        } catch (error) {
            elements.uploadStatus.className = 'upload-status error';
            elements.uploadStatus.textContent = 'Network error during upload.';
            console.error('Upload error:', error);
        } finally {
            isUploading = false;
            elements.fileInput.value = ''; // Reset input
            
            // Hide status after 5 seconds
            setTimeout(() => {
                elements.uploadStatus.hidden = true;
            }, 5000);
        }
    }

    async function sendQuery(question) {
        if (!question.trim() || isQuerying) return;

        // Hide welcome message if present
        const welcomeMsg = elements.chatMessages.querySelector('.welcome-message');
        if (welcomeMsg) welcomeMsg.remove();

        // Add user message
        appendUserMessage(question);
        
        // Add loading indicator
        const loadingId = appendLoadingIndicator();
        
        isQuerying = true;
        elements.queryInput.value = '';
        elements.submitBtn.disabled = true;

        try {
            const response = await fetch(`${API_BASE_URL}/query`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    question: question,
                    top_k: 5
                })
            });
            
            const data = await response.json();
            
            // Remove loading
            document.getElementById(loadingId).remove();
            
            if (response.ok) {
                appendAssistantMessage(data);
            } else {
                appendErrorMessage(data.detail || 'Failed to get answer.');
            }
        } catch (error) {
            document.getElementById(loadingId).remove();
            appendErrorMessage('Network error while querying.');
            console.error('Query error:', error);
        } finally {
            isQuerying = false;
            elements.submitBtn.disabled = false;
            elements.queryInput.focus();
        }
    }

    // ----------------------------------------------------------------------
    // UI Rendering
    // ----------------------------------------------------------------------

    function renderDocuments(documents) {
        elements.docCount.textContent = documents.length;
        
        if (documents.length === 0) {
            elements.documentsList.innerHTML = `<div class="empty-state">No documents uploaded</div>`;
            return;
        }

        elements.documentsList.innerHTML = '';
        
        documents.forEach(doc => {
            const docEl = document.createElement('div');
            docEl.className = 'doc-item';
            
            // Format date
            let dateStr = 'Unknown';
            if (doc.upload_time) {
                const date = new Date(doc.upload_time);
                dateStr = date.toLocaleDateString();
            }

            docEl.innerHTML = `
                <div class="doc-info">
                    <div class="doc-icon">
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>
                    </div>
                    <div class="doc-details">
                        <div class="doc-name" title="${doc.document_name}">${doc.document_name}</div>
                        <div class="doc-meta">${doc.num_chunks} chunks • ${dateStr}</div>
                    </div>
                </div>
                <button class="btn btn-delete" data-id="${doc.document_id}" title="Delete document">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path></svg>
                </button>
            `;
            
            const delBtn = docEl.querySelector('.btn-delete');
            delBtn.addEventListener('click', () => deleteDocument(doc.document_id));
            
            elements.documentsList.appendChild(docEl);
        });
    }

    function appendUserMessage(text) {
        const msgEl = document.createElement('div');
        msgEl.className = 'message user';
        msgEl.innerHTML = `
            <div class="message-content">
                <p>${escapeHTML(text)}</p>
            </div>
        `;
        elements.chatMessages.appendChild(msgEl);
        scrollToBottom();
    }

    function appendLoadingIndicator() {
        const id = 'loading-' + Date.now();
        const msgEl = document.createElement('div');
        msgEl.className = 'message assistant';
        msgEl.id = id;
        msgEl.innerHTML = `
            <div class="message-content">
                <div class="typing-indicator">
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                    <div class="typing-dot"></div>
                </div>
            </div>
        `;
        elements.chatMessages.appendChild(msgEl);
        scrollToBottom();
        return id;
    }

    function appendErrorMessage(text) {
        const msgEl = document.createElement('div');
        msgEl.className = 'message assistant';
        msgEl.innerHTML = `
            <div class="message-content" style="border-color: var(--error); color: var(--error);">
                <p>⚠️ ${escapeHTML(text)}</p>
            </div>
        `;
        elements.chatMessages.appendChild(msgEl);
        scrollToBottom();
    }

    function appendAssistantMessage(data) {
        const msgEl = document.createElement('div');
        msgEl.className = 'message assistant';
        
        // Format answer (simple markdown to HTML for paragraphs)
        const formattedAnswer = data.answer.split('\n\n').map(p => `<p>${escapeHTML(p)}</p>`).join('');
        
        let html = `<div class="message-content">${formattedAnswer}</div>`;
        
        // Add Grounding Badge
        if (data.grounded) {
            html += `
                <div class="verification-badge verified">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"></polyline></svg>
                    Grounded Answer
                </div>
            `;
        } else {
            html += `
                <div class="verification-badge unverified">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                    Unverified / Out of Context
                </div>
            `;
        }
        
        // Add Citations
        if (data.citations && data.citations.length > 0) {
            let citationsHtml = `
                <div class="citations-container">
                    <div class="citations-title">Sources</div>
            `;
            
            data.citations.forEach(citation => {
                const docName = citation.source_metadata.document_name || 'Unknown Document';
                const pageInfo = citation.source_metadata.page ? ` — Page ${citation.source_metadata.page}` : '';
                const sectionInfo = citation.source_metadata.section ? ` — ${citation.source_metadata.section}` : '';
                
                citationsHtml += `
                    <div class="source-item">
                        <div class="source-header">
                            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="9 18 15 12 9 6"></polyline></svg>
                            [${citation.id}] ${docName}${pageInfo}
                        </div>
                        <div class="source-content">
                            ${sectionInfo ? `<strong>Section:</strong> ${sectionInfo}<br><br>` : ''}
                            ${escapeHTML(citation.text)}
                        </div>
                    </div>
                `;
            });
            
            citationsHtml += `</div>`;
            html += citationsHtml;
        }

        // Add Retrieval Stats
        if (data.retrieval) {
            html += `
                <div class="retrieval-details">
                    <div class="retrieval-summary">
                        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>
                        Retrieval Details
                    </div>
                    <div class="retrieval-stats">
                        <div><strong>Dense Results:</strong> ${data.retrieval.dense_results}</div>
                        <div><strong>BM25 Results:</strong> ${data.retrieval.bm25_results}</div>
                        <div><strong>Hybrid Pool:</strong> ${data.retrieval.hybrid_results}</div>
                        <div><strong>Reranked:</strong> ${data.retrieval.reranked_results}</div>
                    </div>
                </div>
            `;
        }

        msgEl.innerHTML = html;
        
        // Add event listeners for collapsibles
        const sourceHeaders = msgEl.querySelectorAll('.source-header');
        sourceHeaders.forEach(header => {
            header.addEventListener('click', (e) => {
                const item = e.currentTarget.closest('.source-item');
                item.classList.toggle('expanded');
            });
        });

        const retrievalSummary = msgEl.querySelector('.retrieval-summary');
        if (retrievalSummary) {
            retrievalSummary.addEventListener('click', (e) => {
                const item = e.currentTarget.closest('.retrieval-details');
                item.classList.toggle('expanded');
            });
        }

        elements.chatMessages.appendChild(msgEl);
        scrollToBottom();
    }

    function scrollToBottom() {
        elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
    }

    function escapeHTML(str) {
        if (!str) return '';
        return str
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }

    // ----------------------------------------------------------------------
    // Event Listeners
    // ----------------------------------------------------------------------

    // File Upload Drag & Drop
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        elements.dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        elements.dropZone.addEventListener(eventName, () => {
            elements.dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        elements.dropZone.addEventListener(eventName, () => {
            elements.dropZone.classList.remove('dragover');
        }, false);
    });

    elements.dropZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        uploadFiles(files);
    }, false);

    // File Upload Click
    elements.browseBtn.addEventListener('click', () => {
        elements.fileInput.click();
    });

    elements.fileInput.addEventListener('change', (e) => {
        uploadFiles(e.target.files);
    });

    // Query Submission
    elements.queryForm.addEventListener('submit', (e) => {
        e.preventDefault();
        sendQuery(elements.queryInput.value);
    });
});
