#!/usr/bin/env bash

# Basic example script for TRIPLE
# Uses sample data (50 users) with Llama-3.2-3B model

echo "=========================================="
echo "TRIPLE: TPB-based Rating Prediction"
echo "Running with sample data (50 users)"
echo "=========================================="
echo ""

# Configuration
MODEL="meta-llama/Llama-3.2-3B-Instruct"
BATCH_SIZE=16
MAX_REFINEMENTS=3
TENSOR_PARALLEL=1  # Use 1 GPU

echo "Model: $MODEL"
echo "Batch Size: $BATCH_SIZE"
echo "Max Refinements: $MAX_REFINEMENTS"
echo "GPUs: $TENSOR_PARALLEL"
echo ""

# Run sequential profile refinement
python update.py \
    --model_name "$MODEL" \
    --tensor_parallel_size $TENSOR_PARALLEL \
    --max_refinements $MAX_REFINEMENTS \
    --batch_size $BATCH_SIZE

echo ""
echo "=========================================="
echo "Experiment completed!"
echo "Results saved in: sequential_refinement/"
echo "=========================================="
