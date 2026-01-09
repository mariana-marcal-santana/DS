
import pytest
from playwright.sync_api import sync_playwright, expect
import threading
import http.server
import socketserver
import os
import time
import requests

# Configuration
@pytest.fixture(scope="module")
def frontend_server():
    """Fixture that points to the main Flask app serving the frontend."""
    # We assume the server is running on port 5000 as per instructions
    return "http://localhost:5000"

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
        # Close dropdown by clicking header (simulating user finishing selection)
        page.click("h1") 
        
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
        expect(result_locator).to_be_visible(timeout=30000) # Increased timeout
        
        text = result_locator.inner_text()
        print(f"DEBUG: Full Result Text: {text}")
        print(f"DEBUG: Full Result HTML: {result_locator.inner_html()}")
        
        if "Error" in text:
             print("TEST FAILURE: Error message detected in results.")
        
        # Check for key metrics (CSS transforms these to Uppercase)
        # Check for key metrics (Case sensitive match with UI)
        # Check for key metrics (CSS transforms these to Uppercase)
        # Check for key metrics (Case sensitive match with UI)
        text_lower = text.lower()
        assert "accuracy" in text_lower
        assert "precision" in text_lower
        assert "recall" in text_lower
        assert "f1-score" in text_lower
        assert "%" in text
        
        browser.close()

def test_searchable_dropdown_interaction(frontend_server):
    """
    E2E Test for Searchable Dropdown:
    1. Open Frontend
    2. Focus on 'Origin'
    3. Type 'JFK'
    4. Verify list filters
    5. Click option
    6. Verify selection
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(frontend_server)
        
        # 1. Type in Origin
        # The wrapper logic triggers on focus/input
        origin_input = page.locator("#Origin")
        origin_input.click()
        origin_input.type("JFK", delay=100)
        
        # 2. Verify options appear
        options = page.locator("#list-origin .custom-option")
        expect(options.first).to_be_visible()
        
        # 3. Check first option text (should contain JFK)
        first_text = options.first.inner_text()
        assert "JFK" in first_text
        
        # 4. Click option
        options.first.click()
        
        # 5. Verify input value
        expect(origin_input).to_have_value("JFK")
        
        browser.close()

def test_form_validation(frontend_server):
    """
    E2E Test for Form Validation:
    1. Open Frontend
    2. Select Model (required to reach form validation)
    3. Click Predict with empty fields
    4. Verify browser validation (checkValidity is false)
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(frontend_server)
        
        # Select model first (otherwise alert blocks us)
        page.click("#wrapper-single .custom-select-trigger")
        page.click("#wrapper-single .custom-option >> nth=0")
        
        # Click predict without filling anything
        page.click("#btn-predict")
        
        # Check validity of a required field (e.g. Origin)
        is_valid = page.evaluate("document.getElementById('Origin').checkValidity()")
        assert is_valid is False, "Origin field should be invalid when empty"
        
        # Fill it and check again
        page.fill("#Origin", "JFK")
        is_valid_after = page.evaluate("document.getElementById('Origin').checkValidity()")
        assert is_valid_after is True
        
        browser.close()

def test_multi_model_selection_batch(frontend_server):
    """
    E2E Test for Multi-Model Selection:
    1. Open Frontend -> Batch Tab
    2. Open Model Dropdown
    3. Select two models
    4. Verify trigger text shows comma separated list
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(frontend_server)
        
        # Switch tab
        page.click("button[onclick=\"switchTab('batch')\"]")
        
        # Open dropdown
        page.click("#wrapper-batch .custom-select-trigger")
        
        # Select first two options
        # Note: logic toggles 'selected' class
        # Current State: KNN might be pre-selected (Default)
        
        opts = page.locator("#wrapper-batch .custom-option")
        count = opts.count()
        if count < 2:
            pytest.skip("Not enough models to test multi-selection")

        # Strategy: Ensure the first 2 distinct items are selected.
        # If item 0 is not selected, click it. 
        # If item 1 is not selected, click it.
        # If item i IS selected, do nothing (keep it selected).
        
        # We target indices 0 and 1 (usually DT and KNN/GB)
        # We need to capture their names for assertion
        names = []
        
        for i in range(2):
            opt = opts.nth(i)
            class_attr = opt.get_attribute("class")
            is_selected = "selected" in class_attr
            
            if not is_selected:
                opt.click()
            
            names.append(opt.inner_text())
        
        # Verify trigger text
        trigger_text = page.locator("#wrapper-batch .trigger-text").inner_text()
        print(f"Trigger Text: {trigger_text}")
        
        # Both names should be present
        for name in names:
             assert name in trigger_text
             
        assert "," in trigger_text
        
        browser.close()

def test_single_prediction_default_model(frontend_server):
    """
    E2E Test for Default Model (Single Prediction):
    1. Open Frontend
    2. Do NOT select a model (Verify KNN is default)
    3. Fill Form
    4. Submit
    5. Verify Result appears
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(frontend_server)
        
        # 1. Verify Default Model (KNN) is visually selected
        trigger_text = page.locator("#wrapper-single .trigger-text").inner_text()
        print(f"Default Model Selected: {trigger_text}")
        assert "KNN" in trigger_text, "KNN should be selected by default"
        
        # 2. Fill Form (Skip model selection steps)
        page.fill("#FlightDate", "2023-12-25")
        page.fill("#Marketing_Airline_Network", "AA")
        page.fill("#Operating_Airline", "AA")
        page.fill("#Origin", "JFK")
        page.fill("#Dest", "LAX")
        page.fill("#CRSDepTime", "0800")
        page.fill("#CRSArrTime", "1100")
        page.fill("#CRSElapsedTime", "360")
        
        # 3. Submit
        page.click("#btn-predict")
        
        # 4. Verify Result
        result_locator = page.locator("#result-single")
        expect(result_locator).to_be_visible(timeout=5000)
        
        text = result_locator.inner_text()
        print(f"Prediction Result (Default Model): {text}")
        assert "DELAYED" in text or "ON TIME" in text
        
        browser.close()
