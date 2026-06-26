// Global state
let analysisData = null;

// DOM Elements
const uploadForm = document.getElementById('uploadForm');
const audioFile = document.getElementById('audioFile');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const fileSize = document.getElementById('fileSize');
const analyzeBtn = document.getElementById('analyzeBtn');
const spinner = document.getElementById('spinner');
const logsSection = document.getElementById('logsSection');
const logsContainer = document.getElementById('logsContainer');
const resultsSection = document.getElementById('resultsSection');
const errorMessage = document.getElementById('errorMessage');
const errorText = document.getElementById('errorText');

// File input change handler
audioFile.addEventListener('change', function() {
    if (this.files && this.files[0]) {
        const file = this.files[0];
        fileName.textContent = file.name;
        fileSize.textContent = formatFileSize(file.size);
        fileInfo.style.display = 'block';
    }
});

// Form submission
uploadForm.addEventListener('submit', async function(e) {
    e.preventDefault();
    
    if (!audioFile.files || !audioFile.files[0]) {
        showError('Please select an audio file');
        return;
    }

    // Reset UI
    hideError();
    resultsSection.style.display = 'none';
    logsContainer.innerHTML = '';
    addLog('Initializing system...', 'info');
    
    // Show spinner
    spinner.style.display = 'block';
    logsSection.style.display = 'block';
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = '⏳ Processing...';

    try {
        // Initialize models
        addLog('Loading Whisper...', 'info');
        addLog('Loading Pyannote...', 'info');
        addLog('Detecting Speakers...', 'info');
        addLog('Transcribing...', 'info');
        addLog('Translating...', 'info');

        const formData = new FormData();
        formData.append('audio', audioFile.files[0]);

        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (response.ok && result.status === 'success') {
            analysisData = result.data;
            addLog('Done.', 'success');
            displayResults(analysisData);
        } else {
            addLog('Error: ' + (result.message || 'Unknown error'), 'error');
            showError(result.message || 'Analysis failed');
        }
    } catch (error) {
        console.error('Error:', error);
        addLog('Error: ' + error.message, 'error');
        showError('Network error: ' + error.message);
    } finally {
        spinner.style.display = 'none';
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = '⚡ Analyze Audio';
    }
});

function addLog(message, type = 'info') {
    const logEntry = document.createElement('div');
    logEntry.className = `log-entry ${type}`;
    logEntry.textContent = '> ' + message;
    logsContainer.appendChild(logEntry);
    logsContainer.scrollTop = logsContainer.scrollHeight;
}

function showError(message) {
    errorText.textContent = message;
    errorMessage.style.display = 'block';
}

function hideError() {
    errorMessage.style.display = 'none';
}

function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

function displayResults(data) {
    // Update summary
    const summary = data.summary;
    document.getElementById('totalSpeakers').textContent = summary.total_speakers;
    document.getElementById('duration').textContent = summary.duration.toFixed(2) + 's';
    document.getElementById('primaryLanguage').textContent = summary.primary_language.toUpperCase();
    document.getElementById('avgPitch').textContent = summary.average_pitch.toFixed(2) + ' Hz';
    document.getElementById('avgEnergy').textContent = summary.average_energy.toFixed(4);

    // Populate results table
    const tableBody = document.getElementById('resultsTableBody');
    tableBody.innerHTML = '';

    data.results.forEach(result => {
        const row = document.createElement('tr');
        
        const cells = [
            result.start,
            result.end,
            result.speaker,
            result.language.toUpperCase(),
            result.original_transcript,
            result.english_translation,
            result.pitch,
            result.energy.toFixed(4),
            result.gender,
            result.age_group,
            result.confidence.toFixed(2) + '%'
        ];

        cells.forEach((cell, index) => {
            const td = document.createElement('td');
            td.textContent = cell;
            
            // Add title for long text (transcripts)
            if (index === 4 || index === 5) {
                td.title = cell;
            }
            
            row.appendChild(td);
        });

        tableBody.appendChild(row);
    });

    // Show results section
    resultsSection.style.display = 'block';
}

function downloadJSON() {
    if (!analysisData) {
        showError('No analysis data available');
        return;
    }

    const dataStr = JSON.stringify(analysisData, null, 2);
    const dataUri = 'data:application/json;charset=utf-8,'+ encodeURIComponent(dataStr);
    
    const exportFileDefaultName = 'speech_analysis_' + new Date().getTime() + '.json';
    
    const linkElement = document.createElement('a');
    linkElement.setAttribute('href', dataUri);
    linkElement.setAttribute('download', exportFileDefaultName);
    linkElement.click();
}

function downloadCSV() {
    if (!analysisData) {
        showError('No analysis data available');
        return;
    }

    const results = analysisData.results;
    const headers = [
        'Start (s)',
        'End (s)',
        'Speaker',
        'Language',
        'Original Transcript',
        'English Translation',
        'Pitch (Hz)',
        'Energy',
        'Gender',
        'Age Group',
        'Confidence'
    ];

    // Build CSV
    let csv = headers.join(',') + '\n';
    
    results.forEach(result => {
        const row = [
            result.start,
            result.end,
            result.speaker,
            result.language,
            '"' + result.original_transcript.replace(/"/g, '""') + '"',
            '"' + result.english_translation.replace(/"/g, '""') + '"',
            result.pitch,
            result.energy.toFixed(4),
            result.gender,
            result.age_group,
            result.confidence.toFixed(2)
        ];
        csv += row.join(',') + '\n';
    });

    const dataUri = 'data:text/csv;charset=utf-8,'+ encodeURIComponent(csv);
    const exportFileDefaultName = 'speech_analysis_' + new Date().getTime() + '.csv';
    
    const linkElement = document.createElement('a');
    linkElement.setAttribute('href', dataUri);
    linkElement.setAttribute('download', exportFileDefaultName);
    linkElement.click();
}

// Drag and drop
const fileLabel = document.querySelector('.file-label');

fileLabel.addEventListener('dragover', (e) => {
    e.preventDefault();
    fileLabel.style.background = '#667eea';
    fileLabel.style.color = 'white';
});

fileLabel.addEventListener('dragleave', (e) => {
    e.preventDefault();
    fileLabel.style.background = '';
    fileLabel.style.color = '';
});

fileLabel.addEventListener('drop', (e) => {
    e.preventDefault();
    fileLabel.style.background = '';
    fileLabel.style.color = '';
    
    const files = e.dataTransfer.files;
    if (files && files[0]) {
        audioFile.files = files;
        const event = new Event('change', { bubbles: true });
        audioFile.dispatchEvent(event);
    }
});

// Show/hide tooltips on table cells
document.addEventListener('DOMContentLoaded', function() {
    const cells = document.querySelectorAll('.results-table td');
    cells.forEach(cell => {
        if (cell.offsetWidth < cell.scrollWidth) {
            cell.title = cell.textContent;
        }
    });
});
