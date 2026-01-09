import os
import glob
import joblib
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from pipeline.utils import FlightFeatureEngineer

app = Flask(__name__)
CORS(app)

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PIPELINE_PATH = os.path.join(MODEL_DIR, "pipeline.joblib")

# Global Stores
LOADED_MODELS = {} # Dictionary to store model objects: { "dt": model }
MODEL_METADATA = [] # List for the frontend: [ {"id": "dt", "name": "Decision Trees"}, ... ]
FORM_OPTIONS = {} # Store airports and airlines
PIPELINE = None
DEFAULT_MODEL_ID = "knn" # Default model if none selected

# Specific Model Name Mapping as requested
NAME_MAPPING = {
    "dt": "Decision Trees",
    "gb": "Gradient Boosting",
    "knn": "KNN",
    "lr": "Logistic Regression",
    "mlp": "Multi-layer perceptron",    
    "nb": "Naive Bayes",
    "rf": "Random Forests"
}

def load_startup_artifacts():
    """
    Loads the pipeline and all models from the disk on startup.
    Populates LOADED_MODELS and MODEL_METADATA.
    """
    global PIPELINE, LOADED_MODELS, MODEL_METADATA
    
    print("--- Starting Server Artifact Loading ---")

    # 1. Load Pipeline
    if not os.path.exists(PIPELINE_PATH):
        print(f"CRITICAL WARNING: Pipeline file not found at {os.path.abspath(PIPELINE_PATH)}")
    else:
        try:
            PIPELINE = joblib.load(PIPELINE_PATH)
            print(f"SUCCESS: Loaded Pipeline from {PIPELINE_PATH}")
        except Exception as e:
            print(f"CRITICAL ERROR: Failed to load pipeline. {e}")

    # 2. Scan and Load Models
    if not os.path.exists(MODEL_DIR):
        print(f"ERROR: Model directory '{MODEL_DIR}' does not exist.")
        return False

    # Find all .joblib files in prediction_objects
    search_pattern = os.path.join(MODEL_DIR, "*.joblib")
    found_files = glob.glob(search_pattern)
    
    if not found_files:
        print(f"WARNING: No .joblib files found in {MODEL_DIR}")

    for filepath in found_files:
        filename = os.path.basename(filepath)
        
        # Extract ID: "model_dt.joblib" -> "dt", "model_knn.joblib" -> "knn"
        base_name = os.path.splitext(filename)[0]
        
        # User requested specific logic: Force remove "model_" prefix if matches
        if base_name.startswith("model_"):
             model_id = base_name[6:] # Slice off "model_"
        else:
             model_id = base_name
             
        # Skip the pipeline file if it accidentally ended up in this folder
        if "pipeline" in model_id:
            continue

        # Get the "Pretty Name" for the UI
        display_name = NAME_MAPPING.get(model_id, model_id)

        try:
            model = joblib.load(filepath)
            LOADED_MODELS[model_id] = model
            
            MODEL_METADATA.append({
                "id": model_id,
                "name": display_name
            })
            print(f"SUCCESS: Loaded {model_id} ('{display_name}')")
            
        except Exception as e:
            print(f"ERROR: Failed to load model file {filename}: {e}")

    # Sort alphabetical for better UI experience
    MODEL_METADATA.sort(key=lambda x: x["name"])
    
    print(f"--- Startup Complete. {len(LOADED_MODELS)} models loaded. ---")
    
    # 3. Load Form Options (Airports/Airlines)
    global FORM_OPTIONS
    options_path = os.path.join(BASE_DIR, "..", "airports.txt")
    if os.path.exists(options_path):
        try:
            with open(options_path, 'r', encoding='utf-8') as f:
                import json
                FORM_OPTIONS = json.load(f)
            print(f"SUCCESS: Loaded Form Options from airports.txt")
        except Exception as e:
            print(f"ERROR: Failed to load airports.txt: {e}")
    else:
        print(f"WARNING: airports.txt not found at {options_path}")

    return True

# Initialize data loading immediately when this file is imported/run
initialization_success = load_startup_artifacts()



# --- API Endpoints ---

@app.route('/api/models', methods=['GET'])
def list_models():
    """
    Endpoint for Frontend to fetch the list of available models.
    """
    return jsonify(MODEL_METADATA)

@app.route('/api/form-options', methods=['GET'])
def get_form_options():
    """
    Endpoint for Frontend to fetch airports and airlines lists.
    """
    return jsonify(FORM_OPTIONS)


@app.route('/api/predict-single', methods=['POST'])
def predict_single():
    """
    Endpoint for Single Prediction.
    Expects JSON: { "model_name": "dt", "data": { "airline": "AA", ... } }
    """
    if PIPELINE is None:
        return jsonify({"error": "Server Pipeline not loaded. Cannot process data."}), 500

    try:
        req_data = request.json
        model_name = req_data.get("model_name")
        instance_data = req_data.get("data")
        
        # Use Default if missing
        if not model_name or model_name.strip() == "":
            model_name = DEFAULT_MODEL_ID
        
        if not instance_data:
            return jsonify({"error": "Missing 'data'"}), 400
            
        if model_name not in LOADED_MODELS:
            return jsonify({"error": f"Model '{model_name}' not found."}), 404
            
        model = LOADED_MODELS[model_name]
        
        # 1. Create DataFrame from input
        df = pd.DataFrame([instance_data])
        
        # 2. Transform Data using Pipeline
        X_transformed = PIPELINE.transform(df)
        
        # 3. Predict
        prediction = model.predict(X_transformed)
        
        # Handle numpy types
        result = prediction[0]
        if hasattr(result, "item"):
             result = result.item()
             
        return jsonify({"prediction": result})

    except Exception as e:
        return jsonify({"error": f"Prediction Error: {str(e)}"}), 500


@app.route('/api/evaluate-models', methods=['POST'])
def evaluate_models():
    """
    Endpoint for Batch Evaluation.
    Expects Multipart File Upload: 'file' (CSV/JSON)
    Returns metrics for ALL loaded models.
    """
    if not initialization_success:
        return jsonify({"error": "Server initialization failed."}), 500
        
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400
    
    try:
        # 1. Parse File
        if file.filename.endswith('.json'):
            df = pd.read_json(file)
        else:
            # Robust CSV Reading (handle ; vs ,)
            try:
                # Try sniffing
                start_pos = file.tell()
                first_line = file.readline().decode('utf-8')
                file.seek(start_pos) # Reset
                
                if ';' in first_line and ',' not in first_line:
                    sep = ';'
                elif ',' in first_line:
                     sep = ','
                else:
                     sep = None # Let python engine guess

                df = pd.read_csv(file, sep=sep, engine='python' if sep is None else 'c')
                
                # Validation: If we only got 1 column, something is wrong
                if len(df.columns) == 1:
                     # Try again with semicolon if we used comma/default
                     file.seek(start_pos)
                     df_retry = pd.read_csv(file, sep=';')
                     if len(df_retry.columns) > 1:
                         df = df_retry
            except Exception:
                 # Fallback
                 file.seek(0)
                 df = pd.read_csv(file)

        # 1.1 Data Cleaning
        # Remove whitespace from columns to avoid 'Origin ' errors
        df.columns = df.columns.str.strip()
        
        # 2. Find Target Column (Smart Defaulting)
        target_col = "Cancelled" # Default preference
        lower_cols = [c.lower() for c in df.columns]
        
        if "cancelled" in lower_cols: 
            target_col = df.columns[lower_cols.index("cancelled")]
        else: 
            target_col = df.columns[-1]

        if target_col not in df.columns:
            return jsonify({"error": f"Target column '{target_col}' not found"}), 400

        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        # 3. Transform Features
        X_tf = PIPELINE.transform(X)
        
        # 4. Evaluate Models
        results = []
        
        # Determine which models to run
        requested_models_str = request.form.get('model_id')
        if requested_models_str and requested_models_str.strip():
            # Split comma-separated string: "dt,rf" -> ["dt", "rf"]
            models_to_run = [m.strip() for m in requested_models_str.split(',') if m.strip()]
        else:
            # Default: Run the Configured Default Model
            if DEFAULT_MODEL_ID and DEFAULT_MODEL_ID in LOADED_MODELS:
                models_to_run = [DEFAULT_MODEL_ID]
            else:
                 # Fallback (First available)
                 models_to_run = list(LOADED_MODELS.keys())

        # Validate and run
        for model_id in models_to_run:
            if model_id not in LOADED_MODELS:
                results.append({"model": model_id, "error": "Model not found on server."})
                continue
                
            model = LOADED_MODELS[model_id]
            d_name = NAME_MAPPING.get(model_id, model_id)
            try:
                pred = model.predict(X_tf)
                acc = accuracy_score(y, pred)
                f1 = f1_score(y, pred, average='weighted', zero_division=0)
                prec = precision_score(y, pred, average='weighted', zero_division=0)
                rec = recall_score(y, pred, average='weighted', zero_division=0)
                
                results.append({
                    "model": model_id,
                    "display_name": d_name,
                    "accuracy": round(acc, 4),
                    "f1_score": round(f1, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec, 4)
                })
            except Exception as e:
                print(f"ERROR: Failed to evaluate model '{model_id}': {e}")
                results.append({"model": model_id, "error": str(e)})
        
        return jsonify(results)

    except Exception as e:
        return jsonify({"error": f"Evaluation Error: {str(e)}"}), 500

# --- UI Serving ---
CLIENT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../client"))
print(f"DEBUG: Serving Client from: {CLIENT_DIR}", flush=True)

@app.route('/')
def serve_index():
    return send_from_directory(CLIENT_DIR, 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(CLIENT_DIR, path)

if __name__ == '__main__':
    print("Starting Flask server...")
    app.run(debug=True, port=5000)
