
import pytest
from playwright.sync_api import sync_playwright, expect
import threading
import http.server
import socketserver
import os
import time
import requests

# Configuration
CLIENT_DIR = os.path.join(os.path.dirname(__file__), '../../client')
PORT = 8081
BACKEND_URL = "http://localhost:5000/api/models"

def run_static_server():
    """Starts a simple HTTP server for the client frontend."""
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=CLIENT_DIR, **kwargs)
            
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        print(f"Serving client at http://localhost:{PORT}")
        httpd.serve_forever()

@pytest.fixture(scope="module")
def frontend_server():
    """Fixture to start/stop the static server in a background thread."""
    # Check if port is already in use (maybe by user)
    try:
        requests.get(f"http://localhost:{PORT}")
        yield f"http://localhost:{PORT}"
        return
    except:
        pass

    server_thread = threading.Thread(target=run_static_server, daemon=True)
    server_thread.start()
    time.sleep(1) # Give it a secon
    yield f"http://localhost:{PORT}"
    # Daemon thread dies when test ends

def test_flight_delay_prediction_flow(frontend_server):
    """
    E2E Test:
    1. Open Frontend
    2. Verify Title
    3. Select Model
    4. Fill Form
    5. Submit
    6. Verify Result appears
    """
    with sync_playwright() as p:
        # Launch browser (headless=False to see it if running locally)
        browser = p.chromium.launch(headless=False, slow_mo=1000) 
        page = browser.new_page()
        
        # 1. Open Page
        print(f"Navigating to {frontend_server}...")
        page.goto(frontend_server)
        
        # 2. Verify Title
        expect(page).to_have_title("Flight Delay Prediction")
        
        # 3. Select Model
        # Click the custom dropdown trigger
        page.click("#wrapper-single .custom-select-trigger")
        # Click the first option (using text or selector)
        page.click("#wrapper-single .custom-option") 
        
        # 4. Fill Form
        page.fill("#FlightDate", "2023-12-25")
        page.fill("#Marketing_Airline_Network", "AA")
        page.fill("#Operating_Airline", "AA")
        page.fill("#Origin", "JFK")
        page.fill("#Dest", "LAX")
        page.fill("#CRSDepTime", "0800")
        page.fill("#CRSArrTime", "1100")
        page.fill("#CRSElapsedTime", "360")
        
        # 5. Submit
        page.click("#btn-predict")
        
        # 6. Verify Result
        # Wait for the result box to be visible
        result_locator = page.locator("#result-single")
        expect(result_locator).to_be_visible(timeout=5000)
        
        # Check text contains actual status
        text = result_locator.inner_text()
        print(f"Prediction Result: {text}")
        assert "DELAYED" in text or "ON TIME" in text
        
        browser.close()

def test_batch_evaluation_flow(frontend_server):
    """
    E2E Test for Batch Evaluation:
    1. Open Frontend
    2. Switch to Batch Tab
    3. Select Model
    4. Upload CSV
    5. Submit
    6. Verify Results (Accuracy/F1)
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=1000)
        page = browser.new_page()
        
        # 1. Open Page
        page.goto(frontend_server)
        
        # 2. Switch to Batch Tab
        page.click("button[onclick=\"switchTab('batch')\"]")
        page.wait_for_timeout(1000) # Wait for tab transition
        expect(page.locator("#tab-batch")).to_be_visible()
        
        # 3. Select Model
        # Click the batch wrapper dropdown
        print("Clicking dropdown trigger...")
        page.click("#wrapper-batch .custom-select-trigger")
        
        # Wait for options (relaxed check)
        # Check if options exist in DOM
        count = page.locator("#wrapper-batch .custom-option").count()
        print(f"Found {count} options in batch dropdown.")
        
        if count == 0:
             page.wait_for_selector("#wrapper-batch .custom-option", timeout=2000)
        
        # Click the first option
        page.click("#wrapper-batch .custom-option >> nth=0", force=True)
        
        # 4. Upload CSV
        # We need to set the input file
        print("Uploading CSV...")
        csv_path = os.path.join(os.path.dirname(__file__), "sample_flight_data.csv")
        page.set_input_files("#csv-file", csv_path)
        
        # Verify file is selected (check file card visibility)
        expect(page.locator("#selected-file-card")).to_be_visible()
        
        # 5. Submit
        # Button should be enabled now
        print("Clicking Evaluate...")
        expect(page.locator("#btn-evaluate")).to_be_enabled()
        page.click("#btn-evaluate", force=True)
        
        # 6. Verify Results
        print("Waiting for results...")
        result_locator = page.locator("#result-batch")
        expect(result_locator).to_be_visible(timeout=20000) # Wait for processing
        
        text = result_locator.inner_text()
        print(f"Batch Result HTML: {result_locator.inner_html()}")
        print(f"Batch Result: {text}")
        
        # Check for key metrics (CSS transforms these to Uppercase)
        assert "ACCURACY" in text
        assert "PRECISION" in text
        assert "RECALL" in text
        assert "F1-SCORE" in text
        assert "%" in text
        
        browser.close()
