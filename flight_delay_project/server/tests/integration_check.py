
import requests
import time
import sys
import threading
import subprocess
import os

def run_server():
    """Starts the Flask server in a subprocess."""
    server_path = os.path.join(os.path.dirname(__file__), "..", "app.py")
    subprocess.run([sys.executable, server_path], check=False)

def wait_for_server(url, timeout=10):
    start = time.time()
    while time.time() - start < timeout:
        try:
            requests.get(url)
            return True
        except requests.ConnectionError:
            time.sleep(1)
    return False

def test_integration():
    base_url = "http://localhost:5000/api"
    print(f"Testing connectivity to {base_url}...")
    
    if not wait_for_server(f"{base_url}/models", timeout=2):
        print("Server not detected. Please run 'python server/app.py' in a separate terminal.")
        return False

    # 1. Fetch Models
    try:
        print("\n[Test 1] Fetching Models...")
        resp = requests.get(f"{base_url}/models")
        if resp.status_code == 200:
            models = resp.json()
            print(f"✅ Success. Found {len(models)} models.")
        else:
            print(f"❌ Failed. Status: {resp.status_code}")
            return False
            
        if not models:
            print("⚠️ No models available to test predictions.")
            return True

        # 2. Test Single Prediction
        print("\n[Test 2] Testing Single Prediction...")
        model_id = models[0]['id']
        payload = {
            "model_name": model_id,
            "data": {
                "FlightDate": "2023-12-25",
                "Origin": "JFK",
                "Dest": "MIA",
                "CRSDepTime": 1000,
                "CRSArrTime": 1300,
                "CRSElapsedTime": 180,
                "Marketing_Airline_Network": "DL",
                "Operating_Airline": "DL"
            }
        }
        
        resp = requests.post(f"{base_url}/predict-single", json=payload)
        if resp.status_code == 200:
            print(f"✅ Prediction Success: {resp.json()}")
        else:
            print(f"❌ Prediction Failed: {resp.text}")

        # 3. Test Batch Evaluation
        print("\n[Test 3] Testing Batch Evaluation...")
        csv_path = os.path.join(os.path.dirname(__file__), "sample_flight_data.csv")
        if not os.path.exists(csv_path):
             print(f"⚠️ Sample CSV not found at {csv_path}, skipping batch test.")
        else:
             with open(csv_path, 'rb') as f:
                 files = {'file': ('sample.csv', f, 'text/csv')}
                 resp = requests.post(f"{base_url}/evaluate-models", files=files)
                 
             if resp.status_code == 200:
                 results = resp.json()
                 print(f"✅ Batch Success. Received metrics for {len(results)} models.")
                 if results:
                     print(f"   First Model Metrics: {results[0]}")
             else:
                 print(f"❌ Batch Failed: {resp.text}")

    except Exception as e:
        print(f"❌ Exception during integration test: {e}")
        return False

    return True

if __name__ == "__main__":
    test_integration()
