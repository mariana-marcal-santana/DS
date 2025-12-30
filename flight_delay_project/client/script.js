const API_URL = "http://localhost:5000/api";
let selectedBatchFile = null;

document.addEventListener("DOMContentLoaded", async () => {
    await fetchModels();

    document.getElementById("predict-form").addEventListener("submit", handlePredict);
    document.getElementById("evaluate-form").addEventListener("submit", handleEvaluate);

    setupDragAndDrop();
    document.getElementById("csv-file").addEventListener("change", handleFileSelect);
});

// Tab Switching Logic
window.switchTab = function (tabName) {
    const buttons = document.querySelectorAll('.tab-btn');
    if (tabName === 'single') {
        buttons[0].classList.add('active');
        buttons[1].classList.remove('active');
    } else {
        buttons[0].classList.remove('active');
        buttons[1].classList.add('active');
    }

    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.remove('active');
    });
    document.getElementById(`tab-${tabName}`).classList.add('active');
};


async function fetchModels() {
    // We target the custom wrappers
    const wrappers = [
        { id: "wrapper-single", inputId: "model-select-single" },
        { id: "wrapper-batch", inputId: "model-select-batch" }
    ];

    // DEFINED FALLBACK LIST (As requested)
    const FALLBACK_MODELS = [
        { id: "dt", name: "Decision Trees" },
        { id: "gb", name: "Gradient Boosting" },
        { id: "knn", name: "KNN" },
        { id: "lr", name: "Logistic Regression" },
        { id: "mlp", name: "Multi-layer perceptron" },
        { id: "nb", name: "Naive Bayes" },
        { id: "rf", name: "Random Forests" }
    ];

    let models = [];

    try {
        const response = await fetch(`${API_URL}/models`);
        if (!response.ok) {
            throw new Error(`Failed to fetch models: ${response.statusText}`);
        }
        models = await response.json();
        console.log("Loaded models from Server:", models);

        // Critical Fix: If server returns empty (e.g. path error), USE FALLBACK
        if (models.length === 0) {
            console.warn("Server returned 0 models. Using FALLBACK list.");
            models = FALLBACK_MODELS;
        }

    } catch (error) {
        console.warn("Server unavailable. Using FALLBACK model list.", error);
        models = FALLBACK_MODELS;
    }

    // Populate UI with whatever we have (Server or Fallback)
    wrappers.forEach(wrapperObj => {
        const wrapper = document.getElementById(wrapperObj.id);
        if (!wrapper) return;

        const optionsContainer = wrapper.querySelector('.custom-options');
        const hiddenInput = document.getElementById(wrapperObj.inputId);
        const triggerText = wrapper.querySelector('.trigger-text');
        const trigger = wrapper.querySelector('.custom-select-trigger');

        // clear existing
        optionsContainer.innerHTML = '';

        models.forEach(model => {
            const li = document.createElement("li");
            li.className = 'custom-option';
            li.textContent = model.name;
            li.dataset.value = model.id;

            li.addEventListener('click', (e) => {
                e.stopPropagation(); // prevent bubbling

                // Update State
                hiddenInput.value = model.id;
                // Update Trigger Text
                triggerText.textContent = model.name;
                triggerText.style.color = 'var(--text-primary)';

                // Update UI Selection state
                wrapper.querySelectorAll('.custom-option').forEach(opt => opt.classList.remove('selected'));
                li.classList.add('selected');

                // Close dropdown
                wrapper.classList.remove('open');
                trigger.classList.remove('open');
            });

            optionsContainer.appendChild(li);
        });

        // Toggle Open/Close
        trigger.addEventListener('click', (e) => {
            e.stopPropagation();
            // Close others
            document.querySelectorAll('.custom-select-wrapper').forEach(w => {
                if (w !== wrapper) {
                    w.classList.remove('open');
                    w.querySelector('.custom-select-trigger').classList.remove('open');
                }
            });

            wrapper.classList.toggle('open');
            trigger.classList.toggle('open');
        });
    });

    // Global click to close
    document.addEventListener('click', () => {
        document.querySelectorAll('.custom-select-wrapper').forEach(w => {
            w.classList.remove('open');
            w.querySelector('.custom-select-trigger').classList.remove('open');
        });
    });
}

// Drag & Drop Setup
function setupDragAndDrop() {
    const zone = document.getElementById("drop-zone");
    if (!zone) return;

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        zone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        zone.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        zone.addEventListener(eventName, unhighlight, false);
    });

    function highlight(e) {
        zone.classList.add('active');
    }

    function unhighlight(e) {
        zone.classList.remove('active');
    }

    zone.addEventListener('drop', handleDrop, false);

    // Allow clicking the entire zone to open file browser
    zone.addEventListener('click', () => {
        document.getElementById("csv-file").click();
    });
}

function handleDrop(e) {
    const dt = e.dataTransfer;
    const files = dt.files;
    handleFiles(files);
}

function handleFileSelect(e) {
    const files = e.target.files;
    handleFiles(files);
}

function handleFiles(files) {
    if (files.length > 0) {
        selectedBatchFile = files[0];
        updateFileState(selectedBatchFile);
    }
}

function updateFileState(file) {
    const dropZone = document.getElementById("drop-zone");
    const fileCard = document.getElementById("selected-file-card");
    const fileNameDisplay = document.getElementById("file-name-display");
    const btnEvaluate = document.getElementById("btn-evaluate");

    if (file) {
        dropZone.style.display = "none";
        fileCard.style.display = "flex";
        fileNameDisplay.textContent = file.name;
        btnEvaluate.disabled = false;
    } else {
        dropZone.style.display = "block";
        fileCard.style.display = "none";
        btnEvaluate.disabled = true;
        document.getElementById("csv-file").value = "";
    }
}

// Exposed globally for onclick
window.removeFile = function () {
    selectedBatchFile = null;
    updateFileState(null);
};


// --- Form Handlers ---

async function handlePredict(e) {
    e.preventDefault();
    const btn = document.getElementById("btn-predict");
    const modelId = document.getElementById("model-select-single").value;

    if (!modelId) {
        alert("Please select a model first!");
        return;
    }

    // New Payload Structure: { model_name: "id", data: { ... } }
    // New Payload Structure matching the requested schema
    const formData = {
        model_name: modelId,
        data: {
            FlightDate: document.getElementById("FlightDate").value, // Date string
            Origin: document.getElementById("Origin").value.trim(),
            Dest: document.getElementById("Dest").value.trim(),
            CRSDepTime: parseInt(document.getElementById("CRSDepTime").value) || 0,
            CRSArrTime: parseInt(document.getElementById("CRSArrTime").value) || 0,
            CRSElapsedTime: parseInt(document.getElementById("CRSElapsedTime").value) || 0,
            Marketing_Airline_Network: document.getElementById("Marketing_Airline_Network").value.trim(),
            Operating_Airline: document.getElementById("Operating_Airline").value.trim()
        }
    };

    const resultBox = document.getElementById("result-single");

    setLoading(btn, true);
    resultBox.classList.remove('visible');

    try {
        // Updated Endpoint
        const response = await fetch(`${API_URL}/predict-single`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(formData)
        });
        const result = await response.json();

        if (result.error) {
            throw new Error(result.error);
        }

        const isDelayed = result.prediction === 1; // 1 = Delayed
        const label = isDelayed ? "DELAYED" : "ON TIME";
        const colorClass = isDelayed ? "status-delayed" : "status-ontime";
        const iconClass = isDelayed ? "fa-circle-exclamation" : "fa-circle-check";

        // Compact Single Result
        const html = `
            <div class="result-compact ${colorClass}">
                <i class="fa-solid ${iconClass}"></i>
                <span class="compact-status">${label}</span>
            </div>
        `;

        resultBox.innerHTML = html;
        resultBox.classList.add('visible');

    } catch (error) {
        resultBox.innerHTML = `<div style="color:var(--danger); padding:1rem;">Error: ${error.message}</div>`;
        resultBox.classList.add('visible');
    } finally {
        setLoading(btn, false);
    }
}

async function handleEvaluate(e) {
    e.preventDefault();
    const btn = document.getElementById("btn-evaluate");
    const modelId = document.getElementById("model-select-batch").value;

    if (!selectedBatchFile) {
        return; // Button should be disabled anyway
    }

    const formData = new FormData();
    formData.append("file", selectedBatchFile);
    // Backend evaluates ALL models, but we might want to filter display

    const resultBox = document.getElementById("result-batch");

    setLoading(btn, true);
    resultBox.classList.remove('visible');

    try {
        // Updated Endpoint
        const response = await fetch(`${API_URL}/evaluate-models`, {
            method: "POST",
            body: formData
        });
        const resultsList = await response.json(); // Returns ARRAY now

        if (resultsList.error) {
            throw new Error(resultsList.error);
        }

        // Logic: The backend returns metrics for ALL models. 
        // The user selected ONE model in the dropdown (modelId).
        // To preserve the UI feel, let's find that specific model's result.

        let targetResult = null;
        if (modelId) {
            targetResult = resultsList.find(r => r.model === modelId);
        }

        // If not found or no model selected, maybe show the first one or error?
        // Fallback to first result if available
        if (!targetResult && resultsList.length > 0) {
            targetResult = resultsList[0];
        } else if (!targetResult) {
            throw new Error("No results returned from evaluation.");
        }

        // Check for specific model error
        if (targetResult.error) {
            throw new Error(targetResult.error);
        }

        const accuracy = (targetResult.accuracy * 100).toFixed(1);
        const f1 = (targetResult.f1_score * 100).toFixed(1);
        const precision = (targetResult.precision * 100).toFixed(1);
        const recall = (targetResult.recall * 100).toFixed(1);

        const modelDisplayName = targetResult.display_name || targetResult.model; // Use display name if avail

        // Helper for conditional coloring
        const getColorClass = (val) => {
            if (val >= 0.85) return 'val-high';
            if (val >= 0.60) return 'val-med';
            return 'val-low';
        };

        const accClass = getColorClass(targetResult.accuracy);
        const f1Class = getColorClass(targetResult.f1_score);
        const precClass = getColorClass(targetResult.precision);
        const recClass = getColorClass(targetResult.recall);

        // Modern Horizontal Card
        const html = `
            <div class="batch-modern-card">
                <div class="batch-info-col">
                    <span class="b-label">Model</span>
                    <span class="b-model-name">${modelDisplayName}</span>
                </div>
                
                <div class="batch-metrics-row">
                    <div class="b-metric">
                        <span class="b-val ${accClass}">${accuracy}%</span>
                        <span class="b-label">Accuracy</span>
                    </div>
                    <div class="b-metric">
                        <span class="b-val ${precClass}">${precision}%</span>
                        <span class="b-label">Precision</span>
                    </div>
                    <div class="b-metric">
                        <span class="b-val ${recClass}">${recall}%</span>
                        <span class="b-label">Recall</span>
                    </div>
                    <div class="b-metric">
                        <span class="b-val ${f1Class}">${f1}%</span>
                        <span class="b-label">F1-Score</span>
                    </div>
                </div>
            </div>
        `;

        resultBox.innerHTML = html;
        resultBox.classList.add('visible');

    } catch (error) {
        resultBox.innerHTML = `<div style="color:var(--danger); padding:1rem;">Error: ${error.message}</div>`;
        resultBox.classList.add('visible');
    } finally {
        setLoading(btn, false);
    }
}

function setLoading(button, isLoading) {
    const span = button.querySelector("span");
    const icon = button.querySelector(".loading-icon");

    if (isLoading) {
        button.disabled = true;
        icon.style.display = "inline-block";
    } else {
        button.disabled = false;
        icon.style.display = "none";
    }
}
