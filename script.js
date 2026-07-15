// Shared Stopwords List matching python/preprocess.py
const STOPWORDS = new Set([
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", 
    "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", 
    "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", 
    "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
]);

// Stemming algorithm matching python/preprocess.py
function stemWord(word) {
    if (word.length <= 3) return word;
    
    // Plurals
    if (word.endsWith('ies')) return word.slice(0, -3) + 'y';
    if (word.endsWith('sses')) return word.slice(0, -2);
    if (word.endsWith('ss')) return word;
    if (word.endsWith('s') && !word.endsWith('us') && !word.endsWith('is') && !word.endsWith('as')) {
        return word.slice(0, -1);
    }
    
    // Past/Continuous tense
    if (word.endsWith('ied')) return word.slice(0, -3) + 'y';
    if (word.endsWith('ed')) return word.slice(0, -2);
    if (word.endsWith('ing')) return word.slice(0, -3);
    
    // Suffixes
    if (word.endsWith('ly')) return word.slice(0, -2);
    if (word.endsWith('ment')) return word.slice(0, -4);
    
    return word;
}

// Text Preprocessing Pipeline
function cleanText(text) {
    if (typeof text !== 'string') return [];
    
    // Lowercase conversion
    let cleaned = text.toLowerCase();
    
    // Remove URLs
    cleaned = cleaned.replace(/https?:\/\/\S+|www\.\S+/g, '');
    
    // Remove email addresses
    cleaned = cleaned.replace(/\S+@\S+/g, '');
    
    // Remove numbers
    cleaned = cleaned.replace(/\d+/g, '');
    
    // Remove special symbols and punctuation (keep letters and spaces)
    cleaned = cleaned.replace(/[^a-zA-Z\s]/g, '');
    
    // Tokenize by splitting on whitespace
    const tokens = cleaned.trim().split(/\s+/);
    if (tokens.length === 1 && tokens[0] === "") return [];
    
    // Filter stopwords and apply stemming
    const processedTokens = [];
    for (const w of tokens) {
        if (w && !STOPWORDS.has(w)) {
            processedTokens.push(stemWord(w));
        }
    }
    return processedTokens;
}

// ML Model Application State
let model = null;

// UI Elements
const themeToggle = document.getElementById('theme-toggle');
const modelStatusIndicator = document.getElementById('model-status-indicator');
const setupAlert = document.getElementById('setup-alert');

const messageInput = document.getElementById('message-input');
const charCounter = document.getElementById('char-counter');
const wordCounter = document.getElementById('word-counter');

const predictBtn = document.getElementById('predict-btn');
const clearBtn = document.getElementById('clear-btn');
const exampleButtons = document.querySelectorAll('.example-btn');

// Result Card elements
const resultCard = document.getElementById('result-card');
const emptyResultState = resultCard.querySelector('.empty-state-content');
const scanningLoader = resultCard.querySelector('.scanning-loader');
const resultContent = resultCard.querySelector('.result-content');
const resultBadge = document.getElementById('result-badge');
const confVal = document.getElementById('conf-val');
const verdictVal = document.getElementById('verdict-val');
const spamProbPct = document.getElementById('spam-prob-pct');
const hamProbPct = document.getElementById('ham-prob-pct');
const spamProbBar = document.getElementById('spam-prob-bar');
const hamProbBar = document.getElementById('ham-prob-bar');

// History Elements
const historyList = document.getElementById('history-list');
const clearHistoryBtn = document.getElementById('clear-history-btn');

// Initialize Theme
function initTheme() {
    const savedTheme = localStorage.getItem('theme') || 'dark';
    document.documentElement.setAttribute('data-theme', savedTheme);
}

// Toggle Theme
themeToggle.addEventListener('click', () => {
    const currentTheme = document.documentElement.getAttribute('data-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', newTheme);
    localStorage.setItem('theme', newTheme);
});

// Load Model Parameters
async function loadModel() {
    try {
        // Attempt to fetch model JSON
        const modelResponse = await fetch('model/model.json');
        if (!modelResponse.ok) {
            throw new Error(`Failed to load model: ${modelResponse.statusText}`);
        }
        model = await modelResponse.json();
        
        // Update Indicator to success
        modelStatusIndicator.className = 'model-status ready';
        modelStatusIndicator.querySelector('.status-text').textContent = 'Model Loaded';
        setupAlert.classList.add('hidden');
        
    } catch (error) {
        console.error("Model loading error:", error);
        modelStatusIndicator.className = 'model-status error';
        modelStatusIndicator.querySelector('.status-text').textContent = 'Not Trained';
        setupAlert.classList.remove('hidden');
        predictBtn.disabled = true;
    }
}

// Update Input Character & Word Counter
messageInput.addEventListener('input', () => {
    const text = messageInput.value;
    const charCount = text.length;
    charCounter.textContent = `${charCount} / 2000 characters`;
    
    const words = text.trim().split(/\s+/).filter(Boolean);
    wordCounter.textContent = `${words.length} word${words.length !== 1 ? 's' : ''}`;
    
    // Enable/Disable buttons based on content
    const hasText = text.trim().length > 0;
    predictBtn.disabled = !hasText || !model;
    clearBtn.disabled = !hasText;
});

// Predict triggers on Enter (without Shift)
messageInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault(); // Prevent line break
        if (predictBtn.disabled === false) {
            predictBtn.click();
        }
    }
});

// Clear Text & Reset Card
clearBtn.addEventListener('click', () => {
    messageInput.value = '';
    charCounter.textContent = '0 / 2000 characters';
    wordCounter.textContent = '0 words';
    
    predictBtn.disabled = true;
    clearBtn.disabled = true;
    
    // Reset prediction results card to empty placeholder
    resultCard.className = 'card result-card empty-state';
    emptyResultState.classList.remove('hidden');
    scanningLoader.classList.add('hidden');
    resultContent.classList.add('hidden');
    
    // Reset widths
    spamProbBar.style.width = '0%';
    hamProbBar.style.width = '0%';
    
    messageInput.focus();
});

// Predefined Example Buttons Action
exampleButtons.forEach(button => {
    button.addEventListener('click', () => {
        const text = button.getAttribute('data-text');
        messageInput.value = text;
        
        // Dispatch input event to refresh counters and button states
        messageInput.dispatchEvent(new Event('input'));
        
        // Execute prediction immediately
        if (model) {
            runPrediction(text);
        }
    });
});

// Multinomial Naive Bayes browser inference calculation
function classify(text) {
    if (!model) return null;
    
    const tokens = cleanText(text);
    
    // 1. Count occurrences of tokens in message
    const counts = {};
    for (const t of tokens) {
        counts[t] = (counts[t] || 0) + 1;
    }
    
    const vocabulary = model.vocabulary;
    const classLogPrior = model.class_log_prior;
    const featureLogProb = model.feature_log_prob;
    
    // 2. Compute joint log likelihood: score[class] = log_prior + sum(count * log_prob)
    // index 0 is HAM, index 1 is SPAM
    let scores = [classLogPrior[0], classLogPrior[1]];
    
    for (const [token, count] of Object.entries(counts)) {
        if (token in vocabulary) {
            const idx = vocabulary[token];
            scores[0] += count * featureLogProb[0][idx]; // ham probability sum
            scores[1] += count * featureLogProb[1][idx]; // spam probability sum
        }
    }
    
    // 3. Exponentiate and normalize using softmax trick to prevent numeric overflow
    const maxScore = Math.max(scores[0], scores[1]);
    const expScores = [
        Math.exp(scores[0] - maxScore),
        Math.exp(scores[1] - maxScore)
    ];
    const sumExp = expScores[0] + expScores[1];
    
    const probHam = expScores[0] / sumExp;
    const probSpam = expScores[1] / sumExp;
    
    const isSpam = probSpam > probHam;
    const verdict = isSpam ? 'SPAM' : 'HAM';
    const confidence = isSpam ? probSpam : probHam;
    
    return {
        verdict,
        confidence,
        probSpam,
        probHam
    };
}

// Perform Prediction & Update UI
function runPrediction(text) {
    // Disable text area & buttons during processing
    messageInput.disabled = true;
    predictBtn.disabled = true;
    predictBtn.querySelector('.btn-text').classList.add('hidden');
    predictBtn.querySelector('.spinner').classList.remove('hidden');
    clearBtn.disabled = true;
    
    // Reset active result classes
    resultCard.className = 'card result-card';
    emptyResultState.classList.add('hidden');
    resultContent.classList.add('hidden');
    scanningLoader.classList.remove('hidden');
    
    // Reset widths
    spamProbBar.style.width = '0%';
    hamProbBar.style.width = '0%';
    
    // Fake typing/scanning delay (850ms) for high-end feeling
    setTimeout(() => {
        const result = classify(text);
        
        // Re-enable elements
        messageInput.disabled = false;
        predictBtn.disabled = false;
        predictBtn.querySelector('.btn-text').classList.remove('hidden');
        predictBtn.querySelector('.spinner').classList.add('hidden');
        clearBtn.disabled = false;
        
        if (!result) return;
        
        // Hide loader & show output content
        scanningLoader.classList.add('hidden');
        resultContent.classList.remove('hidden');
        
        // Populate Result values
        const confidencePct = (result.confidence * 100).toFixed(2) + '%';
        const spamPct = (result.probSpam * 100).toFixed(1) + '%';
        const hamPct = (result.probHam * 100).toFixed(1) + '%';
        
        confVal.textContent = confidencePct;
        verdictVal.textContent = result.verdict;
        spamProbPct.textContent = spamPct;
        hamProbPct.textContent = hamPct;
        
        // Apply SPAM or HAM class cards
        if (result.verdict === 'SPAM') {
            resultCard.classList.add('spam-state');
            resultBadge.textContent = '🚨 SPAM MESSAGE';
        } else {
            resultCard.classList.add('ham-state');
            resultBadge.textContent = '✅ HAM MESSAGE';
        }
        
        // Animate progress bars
        // CSS transitions will animate the widths automatically
        setTimeout(() => {
            spamProbBar.style.width = spamPct;
            hamProbBar.style.width = hamPct;
        }, 50);
        
        // Add to Local Prediction History
        saveToHistory(text, result.verdict, confidencePct);
        
    }, 850);
}

// Trigger Predict Click Action
predictBtn.addEventListener('click', () => {
    const text = messageInput.value.trim();
    if (text && model) {
        runPrediction(text);
    }
});

/* Local Prediction History Management */

function loadHistory() {
    const history = JSON.parse(localStorage.getItem('spam_classifier_history') || '[]');
    
    if (history.length === 0) {
        historyList.innerHTML = `
            <div class="history-empty">No classifications in history yet.</div>
        `;
        clearHistoryBtn.classList.add('hidden');
        return;
    }
    
    clearHistoryBtn.classList.remove('hidden');
    historyList.innerHTML = '';
    
    history.forEach(item => {
        const div = document.createElement('div');
        div.className = `history-item ${item.verdict === 'SPAM' ? 'spam-item' : 'ham-item'}`;
        
        div.innerHTML = `
            <div class="history-item-details">
                <div class="history-msg" title="${escapeHtml(item.message)}">${escapeHtml(item.message)}</div>
                <div class="history-meta">
                    <span class="history-time">${item.time}</span>
                    <span>•</span>
                    <span class="history-conf">Confidence: ${item.confidence}</span>
                </div>
            </div>
            <div class="history-item-actions">
                <span class="badge-sm ${item.verdict === 'SPAM' ? 'spam-badge' : 'ham-badge'}">${item.verdict}</span>
                <button class="delete-btn" data-id="${item.id}" aria-label="Delete this history entry">
                    <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M3 6h18M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"></path>
                    </svg>
                </button>
            </div>
        `;
        
        // Bind delete click
        div.querySelector('.delete-btn').addEventListener('click', () => {
            deleteHistoryItem(item.id);
        });
        
        historyList.appendChild(div);
    });
}

function saveToHistory(message, verdict, confidence) {
    const history = JSON.parse(localStorage.getItem('spam_classifier_history') || '[]');
    
    const newItem = {
        id: Date.now().toString(),
        message: message,
        verdict: verdict,
        confidence: confidence,
        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
    };
    
    // Prepend new item to start
    history.unshift(newItem);
    
    // Cap history items to 50
    if (history.length > 50) {
        history.pop();
    }
    
    localStorage.setItem('spam_classifier_history', JSON.stringify(history));
    loadHistory();
}

function deleteHistoryItem(id) {
    let history = JSON.parse(localStorage.getItem('spam_classifier_history') || '[]');
    history = history.filter(item => item.id !== id);
    localStorage.setItem('spam_classifier_history', JSON.stringify(history));
    loadHistory();
}

clearHistoryBtn.addEventListener('click', () => {
    if (confirm("Are you sure you want to clear your local prediction history?")) {
        localStorage.removeItem('spam_classifier_history');
        loadHistory();
    }
});

// HTML escaping helper to prevent XSS injection in history list
function escapeHtml(text) {
    const map = {
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#039;'
    };
    return text.replace(/[&<>"']/g, m => map[m]);
}

// Initialise App
function initApp() {
    initTheme();
    loadHistory();
    loadModel();
}

// Run Initialization on Page Load
document.addEventListener('DOMContentLoaded', initApp);
