const API_URL = "http://localhost:5000/api";
let selectedBatchFile = null;

// Cache options
let AIRPORTS_DATA = [];
let AIRLINES_DATA = [];

document.addEventListener("DOMContentLoaded", async () => {
    await fetchModels();
    await fetchOptions();

    document.getElementById("predict-form").addEventListener("submit", handlePredict);
    document.getElementById("evaluate-form").addEventListener("submit", handleEvaluate);

    setupDragAndDrop();
    document.getElementById("csv-file").addEventListener("change", handleFileSelect);
});

async function fetchOptions() {
    try {
        const response = await fetch(`${API_URL}/form-options`);
        if (!response.ok) return;

        const data = await response.json();

        if (data.airports) AIRPORTS_DATA = data.airports;
        if (data.airlines) AIRLINES_DATA = data.airlines;

        // Initialize Searchable Dropdowns
        setupSearchableDropdown("wrap-origin", "Origin", "list-origin", AIRPORTS_DATA, 'airport');
        setupSearchableDropdown("wrap-dest", "Dest", "list-dest", AIRPORTS_DATA, 'airport');
        setupSearchableDropdown("wrap-marketing", "Marketing_Airline_Network", "list-marketing", AIRLINES_DATA, 'airline');
        setupSearchableDropdown("wrap-operating", "Operating_Airline", "list-operating", AIRLINES_DATA, 'airline');

    } catch (e) {
        console.warn("Could not fetch form options", e);
    }
}

function setupSearchableDropdown(wrapperId, inputId, listId, data, type) {
    const wrapper = document.getElementById(wrapperId);
    const input = document.getElementById(inputId);
    const list = document.getElementById(listId);

    if (!wrapper || !input || !list) return;

    // Helper to render
    const render = (items) => {
        list.innerHTML = "";
        if (items.length === 0) {
            const li = document.createElement("li");
            li.className = "custom-option";
            li.style.color = "var(--text-secondary)";
            li.textContent = "No matches found";
            list.appendChild(li);
            return;
        }

        // Limit to 50 items for performance
        const subset = items.slice(0, 50);

        subset.forEach(item => {
            const li = document.createElement("li");
            li.className = "custom-option";

            let label = "";
            let value = "";

            if (type === 'airport') {
                value = item.code;
                label = `${item.code} - ${item.city}, ${item.state}`;
            } else {
                value = item; // airline code string
                label = item;
            }

            li.dataset.value = value;
            li.textContent = label;

            li.addEventListener("mousedown", (e) => {
                e.preventDefault(); // Prevent blur
                input.value = value;
                wrapper.classList.remove("open");
            });

            list.appendChild(li);
        });
    };

    // Filter Logic
    const filterData = (query) => {
        if (!query) return data;
        const q = query.toLowerCase();

        return data.filter(item => {
            if (type === 'airport') {
                return item.code.toLowerCase().includes(q) ||
                    item.city.toLowerCase().includes(q) ||
                    item.state.toLowerCase().includes(q);
            } else {
                return item.toLowerCase().includes(q);
            }
        });
    };

    // Events
    input.addEventListener("focus", () => {
        render(filterData(input.value));
        wrapper.classList.add("open");
    });

    input.addEventListener("input", () => {
        render(filterData(input.value));
        wrapper.classList.add("open");
    });

    // Use mousedown on options to prevent blur race condition
    // But we also need blur to close if clicking outside
    input.addEventListener("blur", () => {
        // Delay closing to allow clicks to register
        setTimeout(() => {
            wrapper.classList.remove("open");
        }, 150);
    });
}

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

        const isBatch = (wrapperObj.id === 'wrapper-batch');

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

                if (isBatch) {
                    // MULTI SELECT LOGIC
                    li.classList.toggle('selected');

                    // Collect all selected
                    const selectedEls = wrapper.querySelectorAll('.custom-option.selected');
                    const selectedIds = Array.from(selectedEls).map(el => el.dataset.value);

                    // Update Input: Comma separated
                    hiddenInput.value = selectedIds.join(',');

                    // Update Trigger Text
                    if (selectedIds.length === 0) {
                        triggerText.textContent = "Select models";
                        triggerText.style.color = '';
                    } else if (selectedIds.length === 1) {
                        const m = models.find(m => m.id === selectedIds[0]);
                        triggerText.textContent = m ? m.name : selectedIds[0];
                        triggerText.style.color = 'var(--text-primary)';

                    } else {
                        // Show names joined by comma
                        const selectedNames = selectedIds.map(id => {
                            const m = models.find(mod => mod.id === id);
                            return m ? m.name : id;
                        });
                        triggerText.textContent = selectedNames.join(", ");
                        triggerText.style.color = 'var(--text-primary)';
                    }
                    // Do NOT close dropdown for multi-select
                } else {
                    // SINGLE SELECT LOGIC (Standard)
                    hiddenInput.value = model.id;
                    triggerText.textContent = model.name;
                    triggerText.style.color = 'var(--text-primary)';

                    wrapper.querySelectorAll('.custom-option').forEach(opt => opt.classList.remove('selected'));
                    li.classList.add('selected');

                    wrapper.classList.remove('open');
                    trigger.classList.remove('open');
                }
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

        // ---------------------------------------------------------
        // AUTO-SELECT DEFAULT (KNN) Logic
        // ---------------------------------------------------------
        // Find default model option (KNN) or fallback to first
        let defaultOption = wrapper.querySelector('.custom-option[data-value="knn"]');

        if (!defaultOption) {
            // Fallback to first available if KNN not found
            defaultOption = wrapper.querySelector('.custom-option');
        }

        if (defaultOption) {
            // Simulate selection for visual consistency
            // We can re-use the click logic or duplicate minimal parts.
            if (isBatch) {
                // Batch: Just add 'selected' class and update trigger
                defaultOption.classList.add('selected');
                hiddenInput.value = defaultOption.dataset.value;
                triggerText.textContent = defaultOption.textContent;
                triggerText.style.color = 'var(--text-primary)';
            } else {
                // Single: Set value, text, and selected class
                hiddenInput.value = defaultOption.dataset.value;
                triggerText.textContent = defaultOption.textContent;
                triggerText.style.color = 'var(--text-primary)';
                defaultOption.classList.add('selected');
            }
        }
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

    if (modelId) {
        formData.append("model_id", modelId);
    }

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

        // Logic: The backend returns metrics for ALL models (or selected list).
        // Display them all.

        if (resultsList.length === 0) {
            throw new Error("No results returned.");
        }

        let htmlAccumulator = "";

        // Helper for conditional coloring
        const getColorClass = (val) => {
            if (val >= 0.85) return 'val-high';
            if (val >= 0.60) return 'val-med';
            return 'val-low';
        };

        resultsList.forEach(result => {
            if (result.error) {
                htmlAccumulator += `<div style="color:var(--danger); padding:1rem; border:1px solid #ccc; margin-bottom:1rem; border-radius:8px;">Error for ${result.model}: ${result.error}</div>`;
                return;
            }

            const accuracy = (result.accuracy * 100).toFixed(1);
            const f1 = (result.f1_score * 100).toFixed(1);
            const precision = (result.precision * 100).toFixed(1);
            const recall = (result.recall * 100).toFixed(1);
            const modelDisplayName = result.display_name || result.model;

            const accClass = getColorClass(result.accuracy);
            const f1Class = getColorClass(result.f1_score);
            const precClass = getColorClass(result.precision);
            const recClass = getColorClass(result.recall);

            htmlAccumulator += `
                <div class="batch-modern-card" style="margin-bottom: 1rem;">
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
        });

        resultBox.innerHTML = htmlAccumulator;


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
