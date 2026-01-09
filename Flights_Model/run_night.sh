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

# Parse Argument
SAMPLE_SIZE=$1

if [ -z "$SAMPLE_SIZE" ]; then
    # Phase 1: Optimization
    # NOTE: 100k is sufficient for Hyperparameter Optimization and allows the extensive Grid Search (RF/GB/MLP) to finish overnight.
    # 600k would take drastically longer (days) due to O(N*Trees) complexity in RF/GB and O(N^2) in KNN.
    CMD_OPT="python3 main.py --optimize --sample 200000"
    # Phase 2: Final Training (Full Dataset)
    CMD_TRAIN="python3 main.py --train_final"
else
    echo "Running Debug Mode with Sample $SAMPLE_SIZE"
    CMD_OPT="python3 main.py --optimize --sample $SAMPLE_SIZE"
    CMD_TRAIN="python3 main.py --train_final --sample $SAMPLE_SIZE"
fi

# Phase 1: Optimization
echo "=== PHASE 1: OPTIMIZATION ==="
$CMD_OPT >> pipeline_full_run.log 2>&1

if [ $? -ne 0 ]; then
    echo "Optimization Failed. Check logs."
    exit 1
fi

# Phase 2: Final Training
echo "=== PHASE 2: FINAL TRAINING ==="
$CMD_TRAIN >> pipeline_full_run.log 2>&1

echo "Pipeline Finished at $(date)"
