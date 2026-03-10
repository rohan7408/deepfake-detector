const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('video-input');
const browseBtn = document.getElementById('browse-btn');
const fileInfo = document.getElementById('file-info');
const filenameSpan = document.getElementById('filename');
const clearBtn = document.getElementById('clear-btn');
const analyzeBtn = document.getElementById('analyze-btn');

const uploadSection = document.querySelector('.upload-section');
const loadingState = document.getElementById('loading-state');
const resultsPanel = document.getElementById('results-panel');
const resetBtn = document.getElementById('reset-btn');

const errorToast = document.getElementById('error-toast');
const errorMessage = document.getElementById('error-message');

let currentFile = null;

// UI Event Listeners
browseBtn.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    handleFile(e.target.files[0]);
});

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

clearBtn.addEventListener('click', () => {
    currentFile = null;
    fileInput.value = '';
    fileInfo.classList.add('hidden');
    dropZone.classList.remove('hidden');
});

resetBtn.addEventListener('click', () => {
    resultsPanel.classList.add('hidden');
    uploadSection.classList.remove('hidden');
    clearBtn.click();
});

function handleFile(file) {
    if (!file) return;
    
    if (file.type !== 'video/mp4') {
        showError('Please upload an MP4 video file.');
        return;
    }

    if (file.size > 50 * 1024 * 1024) {
        showError('File too large. Maximum size is 50MB.');
        return;
    }

    currentFile = file;
    filenameSpan.textContent = file.name;
    dropZone.classList.add('hidden');
    fileInfo.classList.remove('hidden');
}

// Upload & Analysis Logic
analyzeBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    // UI State change to loading
    uploadSection.classList.add('hidden');
    loadingState.classList.remove('hidden');
    
    const formData = new FormData();
    formData.append('video', currentFile);

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Server error occurred');
        }

        if (data.error) {
            throw new Error(data.error);
        }

        displayResults(data);

    } catch (err) {
        console.error(err);
        showError(err.message);
        loadingState.classList.add('hidden');
        uploadSection.classList.remove('hidden');
    }
});

function displayResults(data) {
    loadingState.classList.add('hidden');
    resultsPanel.classList.remove('hidden');

    const isFake = data.is_fake;
    const fakePercent = data.fake_percentage.toFixed(1);
    
    // Update Score Circle Diagram
    const scoreCircle = document.getElementById('score-circle');
    const scoreText = document.getElementById('score-text');
    
    // Create the conic gradient animation
    const color = isFake ? "var(--danger)" : "var(--success)";
    scoreCircle.style.background = `conic-gradient(${color} ${fakePercent}%, rgba(255,255,255,0.1) 0%)`;
    scoreText.textContent = `${fakePercent}%`;
    scoreText.style.color = color;

    // Formatted Texts
    document.getElementById('stat-total-faces').textContent = data.total_faces_analyzed;
    document.getElementById('stat-confidence').textContent = `${(data.confidence * 100).toFixed(1)}%`;
    
    const decisionEl = document.getElementById('stat-decision');
    if (isFake) {
        decisionEl.textContent = 'DEEPFAKE';
        decisionEl.style.color = "var(--danger)";
        document.getElementById('result-title').textContent = "Model Detected AI Manipulation";
    } else {
        decisionEl.textContent = 'REAL VIDEO';
        decisionEl.style.color = "var(--success)";
        document.getElementById('result-title').textContent = "Model Detected Organic Content";
    }
}

function showError(msg) {
    errorMessage.textContent = msg;
    errorToast.classList.remove('hidden');
    
    setTimeout(() => {
        errorToast.classList.add('hidden');
    }, 4000);
}
