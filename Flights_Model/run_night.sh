#!/bin/bash
# Script to run the full pipeline
# Usage: ./run_night.sh

echo "Starting Flights Model Pipeline at $(date)"
echo "Logs will be saved to pipeline_full_run.log"

# Cleanup Previous Artifacts
echo "Cleaning up previous run artifacts (Images, Models, Configs)..."
rm -rf images/optimization images/training models
rm -f best_config.json best_params.json grid_search_results.csv pipeline_full_run.log
# Re-create directories just in case python scripts expect them existing (though they typically create them)
mkdir -p images/optimization images/training models

# Phase 1: Optimization (Full Dataset)
# We limit sample size here because KNN/NB tournaments don't need millions of rows.
echo "=== PHASE 1: OPTIMIZATION \(Sample: 300k\) ==="
python3 main.py --optimize --sample 300000 >> pipeline_full_run.log 2>&1

if [ $? -ne 0 ]; then
    echo "Optimization Failed. Check logs."
    exit 1
fi

# Phase 2: Final Training (Full Dataset)
# uses --train_final to load params and train on full data without searching.
echo "=== PHASE 2: FINAL TRAINING \(Full Dataset\) ==="
python3 main.py --train_final >> pipeline_full_run.log 2>&1

echo "Pipeline Finished at $(date)"
