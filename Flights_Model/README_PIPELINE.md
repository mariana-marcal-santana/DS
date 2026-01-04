# Flight Delay Prediction Pipeline

## 1. Overview
This project implements a rigorous, adaptive Machine Learning pipeline to predict flight cancellations.
It uses a modular architecture to ensure data decisions (scaling, balancing, imputation) are driven by empirical tests ("Tournaments") rather than assumptions.

## 2. Architecture
*   `main.py`: The entry point. controls the entire flow.
*   `pipeline/data_loader.py`: Handles raw data extraction, cleaning, and physical feature engineering (Coords, Age, Seats).
*   `pipeline/experiments.py`: Runs optimization tournaments to find the best data transformation strategy (Imputers, Scalers, Balancers).
*   `pipeline/trainer.py`: Trains the final 7 models (NB, LR, KNN, DT, RF, GB, MLP) using the optimal configuration.

## 3. Usage

### A. Run Everything (Recommended)
To load data, run optimization tournaments, and train final models:
```bash
python main.py --all
```
*Note: This may take time as it optimizes parameters.*

### B. Fast Test (Verification)
To run the full pipeline on a small sample (e.g., 50,000 rows):
```bash
python main.py --all --sample 50000
```

### C. Specific Steps
*   **Only Optimize**: `python main.py --optimize` (Saved to `best_config.json`)
*   **Only Train**: `python main.py --train` (Reads `best_config.json`)

## 4. Outputs
*   **Charts**: Saved in `images/` (Confusion Matrices, Feature Importance, Comparison Charts).
*   **Metrics**: Saved in `final_results.csv`.
*   **Config**: Best strategy saved in `best_config.json`.
