import os
import glob
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from pipeline.utils import FlightFeatureEngineer

app = Flask(__name__)
CORS(app)

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Models are in the parent Flights_Model/models directory relative to where the server code might be?
# The user's active file suggests: .../DS/flight_delay_project/server/app.py
# The models are in .../DS/Flights_Model/models
# We need to point to the correct directory.
# Assuming standard structure where `flight_delay_project` is sibling to `Flights_Model`.
# BASE_DIR is .../server
# .. -> flight_delay_project
# .. -> DS
# -> Flights_Model/models
# BASE_DIR is .../server
MODEL_DIR = os.path.join(BASE_DIR, "models")


# Global Stores
LOADED_MODELS = {} 
MODEL_METADATA = [] 
FORM_OPTIONS = {} 
DEFAULT_MODEL_ID = "rf" # Default to RF

# Specific Model Name Mapping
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
    global LOADED_MODELS, MODEL_METADATA
    
    print("--- Starting Server Artifact Loading ---")
    print(f"   Scanning for models in: {MODEL_DIR}")

    if not os.path.exists(MODEL_DIR):
        print(f"ERROR: Model directory '{MODEL_DIR}' does not exist.")
        return False

    global PIPELINE
    
    # 1. Load Preprocessing Pipeline
    pipeline_path = os.path.join(MODEL_DIR, "pipeline.joblib")
    if os.path.exists(pipeline_path):
        try:
            PIPELINE = joblib.load(pipeline_path)
            print(f"SUCCESS: Loaded Pipeline from {pipeline_path}")
        except Exception as e:
            print(f"ERROR: Failed to load pipeline: {e}")
            return False
    else:
        print(f"WARNING: Pipeline not found at {pipeline_path}")
        # Assuming models are full pipelines?
        PIPELINE = None

    # 2. Find Models
    # Support both model_*.joblib (new) and complete_pipeline_*.joblib (legacy)
    search_pattern = os.path.join(MODEL_DIR, "model_*.joblib")
    found_files = glob.glob(search_pattern)
    
    if not found_files:
         # Try legacy
         search_pattern = os.path.join(MODEL_DIR, "complete_pipeline_*.joblib")
         found_files = glob.glob(search_pattern)
    
    if not found_files:
        print(f"WARNING: No models found in {MODEL_DIR}.")

    
    LOADED_MODELS = {}
    MODEL_METADATA = []

    for filepath in found_files:
        filename = os.path.basename(filepath)
        # Ex: complete_pipeline_RF.joblib
        
        # Parse ID
        # remove prefix "complete_pipeline_" and suffix ".joblib"
        if "complete_pipeline_" in filename:
             base = filename.replace("complete_pipeline_", "").replace(".joblib", "")
        else:
             base = filename.replace("model_", "").replace(".joblib", "")
        
        model_id = base.lower() # rf, gb, etc.

        
        display_name = NAME_MAPPING.get(model_id, base)

        try:
            print(f"   Loading {model_id}...")
            model = joblib.load(filepath)
            LOADED_MODELS[model_id] = model
            
            MODEL_METADATA.append({
                "id": model_id,
                "name": display_name
            })
            print(f"SUCCESS: Loaded {model_id}")
            
        except Exception as e:
            print(f"ERROR: Failed to load {filename}: {e}")

    # Sort
    MODEL_METADATA.sort(key=lambda x: x["name"])
    print(f"--- Startup Complete. {len(LOADED_MODELS)} models loaded. ---")
    
    # Load Form Options
    load_form_options()
    return True

def load_form_options():
    global FORM_OPTIONS
    # Try multiple locations for airports.txt (it might be in root DS or datasets)
    # The existing code looked in ../airports.txt
    paths_to_check = [
        os.path.join(BASE_DIR, "..", "airports.txt"),
        os.path.join(BASE_DIR, "../../airports.txt"),
        os.path.join(BASE_DIR, "../../datasets/airports.txt")
    ]
    
    for p in paths_to_check:
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    import json
                    FORM_OPTIONS = json.load(f)
                print(f"SUCCESS: Loaded Form Options from {p}")
                return
            except: pass
            
    print("WARNING: airports.txt not found.")

initialization_success = load_startup_artifacts()

# --- API Endpoints ---

@app.route('/api/models', methods=['GET'])
def list_models():
    return jsonify(MODEL_METADATA)

@app.route('/api/form-options', methods=['GET'])
def get_form_options():
    return jsonify(FORM_OPTIONS)

@app.route('/api/predict-single', methods=['POST'])
def predict_single():
    """
    Expects JSON: { "model_name": "rf", "data": { ... } }
    """
    try:
        req_data = request.json
        model_name = req_data.get("model_name", DEFAULT_MODEL_ID)
        instance_data = req_data.get("data")
        
        if not instance_data: return jsonify({"error": "Missing 'data'"}), 400
        
        # Normalize model name
        model_name = model_name.lower()
        if model_name not in LOADED_MODELS:
            return jsonify({"error": f"Model '{model_name}' not found."}), 404
            
        model = LOADED_MODELS[model_name]
        
        # 1. Create DataFrame
        df = pd.DataFrame([instance_data])
        
        if PIPELINE:
             try:
                 X = PIPELINE.transform(df)
             except Exception as e:
                 return jsonify({"error": f"Pipeline Transformation Failed: {e}"}), 500
        else:
             X = df

        # 2. Predict
        try:
             prediction = model.predict(X)
        except Exception as e:
             return jsonify({"error": f"Model Prediction Failed: {e}"}), 500

        
        # Handle numpy
        result = prediction[0]
        if hasattr(result, "item"): result = result.item()
             
        return jsonify({"prediction": result})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Prediction Error: {str(e)}"}), 500

@app.route('/api/evaluate-models', methods=['POST'])
def evaluate_models():
    if not initialization_success: return jsonify({"error": "Server not initialized"}), 500
    if 'file' not in request.files: return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    if file.filename == '': return jsonify({"error": "Empty filename"}), 400
    
    try:
        # 1. Load Data
        df = pd.read_csv(file) # Simplified for brevity, assume CSV
        
        # 2. Identify Target
        target_col = "Cancelled"
        if target_col not in df.columns:
            return jsonify({"error": f"Target '{target_col}' not found"}), 400
            
        y = df[target_col]
        X = df.drop(columns=[target_col])
        
        print(f"   [Evaluate] Target 'Cancelled' found. Distribution: {y.value_counts().to_dict()}")
        
        # 3. Evaluate requested models
        results = []
        requested = request.form.get('model_id', '')
        models_to_run = [m.strip().lower() for m in requested.split(',')] if requested.strip() else list(LOADED_MODELS.keys())
        
        # TRANSFORM ONCE optimization
        X_tf = None
        if PIPELINE:
            print(f"   [Evaluate] Transforming Data with Pipeline Steps: {list(PIPELINE.named_steps.keys())}")
            # Check if balancer exists (should not)
            if 'bal' in PIPELINE.named_steps or 'sampler' in PIPELINE.named_steps:
                 print("   [WARNING] Balancer/Sampler detected in Pipeline! This should not happen for inference.")
                 
            try:
                X_tf = PIPELINE.transform(X)
                print(f"   [Evaluate] Shape before: {X.shape}, Shape after: {X_tf.shape}")
                
                # Check for NaNs
                if hasattr(X_tf, "isnull"):
                     nans = X_tf.isnull().sum().sum()
                else:
                     nans = np.isnan(X_tf).sum()
                print(f"   [Evaluate] NaNs after transform: {nans}")
                
            except Exception as e:
                print(f"   [Evaluate] Pipeline Transform Failed: {e}")
                return jsonify({"error": f"Pipeline Transform Failed: {e}"}), 400
        else:
            X_tf = X
        
        for mid in models_to_run:
            if mid in LOADED_MODELS:
                model = LOADED_MODELS[mid]
                try:
                    pred = model.predict(X_tf)
                    
                    # Debug Preds
                    unique, counts = np.unique(pred, return_counts=True)
                    print(f"   [Evaluate] Model {mid} Predictions: {dict(zip(unique, counts))}")

                    results.append({
                        "model": mid,
                        "accuracy": round(accuracy_score(y, pred), 4),
                        "f1_score": round(f1_score(y, pred, average='weighted'), 4),
                        "precision": round(precision_score(y, pred, average='weighted'), 4),
                        "recall": round(recall_score(y, pred, average='weighted'), 4)
                    })
                except Exception as e:
                    results.append({"model": mid, "error": str(e)})

        return jsonify(results)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Client Serving
CLIENT_DIR = os.path.abspath(os.path.join(BASE_DIR, "../client"))
@app.route('/')
def serve_index():
    return send_from_directory(CLIENT_DIR, 'index.html')
@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(CLIENT_DIR, path)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
