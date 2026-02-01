# TRIPLE: TPB-based Rating Prediction with Iterative ProfiLE Refinement

This repository contains the official implementation of **TRIPLE** from the paper:

> **Externalizing Social-Cognitive Structures for User Modeling: Toward Theory-Driven Profiling with LLMs**
> *Taehyung Noh, Seungwan Jin, Haein Yeo, Kyungsik Han*
> CIKM 2025

This work presents a dynamic persona modeling system using the **Theory of Planned Behavior (TPB)** for product rating prediction on the **LaMP-3** dataset.

## Overview

The system generates and iteratively refines user profiles based on TPB components (Attitude, Subjective Norm, Perceived Behavioral Control) to improve rating predictions using local VLLM inference.

**Dataset:** This work uses the **LaMP-3 (Product Rating)** benchmark from the LaMP (Language Model Personalization) dataset collection.

## Project Structure

```
TRIPLE_CIKM/
├── update.py                    # Main: Sequential TPB profile system with iterative refinement
├── refinement.py                # Profile refinement experiments using VLLM
├── evaluation.py                # Performance analysis and metrics calculation
├── profile_test.py              # Profile generation and testing pipeline
├── run_fusion.py                # Fusion-based profile generation
├── prompts/                     # Prompt templates for TPB profile generation
│   ├── profile_generate.txt     # Base TPB profile generation
│   ├── profile_refine.txt       # Profile refinement based on errors
│   └── rating_predict.txt       # Rating prediction prompts
└── datasets/                    # Dataset folder (download required)
    └── .gitkeep                 # See instructions below for dataset download
└── run_example.sh               # Example execution script with sample data
```

## Key Features

- **TPB-based Profile Modeling**: User profiles composed of Attitude, Subjective Norm, and Perceived Behavioral Control
- **Iterative Refinement**: Profiles are refined up to 5 times based on prediction errors
- **Structured Output**: Uses Pydantic for reliable JSON output from LLMs
- **Multi-GPU Support**: Tensor parallelism for large models via VLLM
- **Automatic Evaluation**: MSE, RMSE, MAE metrics with optimal refinement step selection

## Setup

### 1. Install Dependencies

```bash
pip install vllm pydantic pandas numpy scikit-learn tqdm
```

### 2. Configure Environment

Set your Hugging Face token and cache directory:

```bash
export HF_HOME="/path/to/hf_cache"
export HF_TOKEN="your_huggingface_token"
```

Or modify the environment variables in the Python scripts:
- `update.py` (lines 14-15)
- `refinement.py` (lines 14-15)
- `profile_test.py` (lines 14-15)
- `run_fusion.py` (lines 14-15)

### 3. Download LaMP-3 Dataset (Required)

**Dataset is not included** in this repository due to size constraints. This work uses the **LaMP-3 (Product Rating)** benchmark.

**Download Instructions:**
1. Visit: https://lamp-benchmark.github.io/download
2. Download **LaMP-3** dataset files
3. Place the following files in `datasets/` folder:
   - `time_based_dev_questions.json` (~420MB, 2,500 users with review histories)
   - `time_based_dev_outputs.json` (~150KB, ground truth ratings)
   - `testset.csv` (~1.4MB, test set)

**For quick testing:** You can create a smaller sample by taking the first 50-100 users from the JSON files

**Dataset Details:**
- Task: Product rating prediction (1-5 scale)
- Domain: Amazon product reviews
- Total users: 2,500
- User profiles: Historical review data
- Test set: Time-based split for realistic evaluation

## Usage

### Quick Start: Sequential Profile Refinement

```bash
# Run with Llama-3.2-3B model
python update.py \
    --model_name "meta-llama/Llama-3.2-3B-Instruct" \
    --tensor_parallel_size 2 \
    --max_refinements 5 \
    --batch_size 32
```

### Run with Example Script

```bash
# Quick start with pre-configured settings
bash run_example.sh

# Or customize your run
python update.py \
    --model_name "meta-llama/Llama-3.2-3B-Instruct" \
    --tensor_parallel_size 1 \
    --max_refinements 3 \
    --batch_size 16
```

### Evaluate Results

```bash
python evaluation.py --result_dir "sequential_refinement/your_result_folder"
```

## Key Command-Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_name` | HuggingFace model name | `meta-llama/Llama-3.2-3B-Instruct` |
| `--tensor_parallel_size` | Number of GPUs for tensor parallelism | `2` |
| `--max_refinements` | Maximum refinement iterations | `5` |
| `--error_threshold` | Error threshold for early stopping | `0.5` |
| `--batch_size` | Batch size for inference | `32` |
| `--max_reviews_to_use` | Maximum reviews per user | `None` (all) |

## How It Works

### 1. Profile Generation
- User's review history → TPB-based profile
- Components: Attitude, Subjective Norm, Perceived Behavioral Control

### 2. Rating Prediction
- Profile + New review → Predicted rating (1-5)
- Uses structured JSON output via Pydantic

### 3. Iterative Refinement
```
Initial Profile → Predict → Calculate Error
    ↓
Refine Profile based on errors → Predict → Calculate Error
    ↓
Repeat up to max_refinements times
    ↓
Select optimal refinement step (lowest error)
```

### 4. Evaluation
- Calculate MSE, RMSE, MAE at each refinement step
- Identify optimal refinement step per user
- Aggregate metrics across all users

## Output Format

### Sequential Refinement Results
Each user generates a JSON file: `user_{id}_sequential.json`

```json
{
  "user_id": "910",
  "profiles": [...],  // Profile at each refinement step
  "test_predictions": [...],  // Predictions on test set
  "summary": {
    "all_errors": [1.2, 0.9, 0.7, 0.65, 0.68],  // MAE at each step
    "all_mse": [...],
    "all_rmse": [...]
  },
  "optimal_result": {
    "optimal_refinement_step": 3,
    "optimal_mae": 0.65
  }
}
```

## Models Tested

- `meta-llama/Llama-3.2-3B-Instruct`
- `meta-llama/Llama-3.1-8B-Instruct`
- `Qwen/Qwen2.5-32B-Instruct`
- `google/gemma-2-27b-it`

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{noh2025triple,
  title={Externalizing Social-Cognitive Structures for User Modeling: Toward Theory-Driven Profiling with LLMs},
  author={Noh, Taehyung and Jin, Seungwan and Yeo, Haein and Han, Kyungsik},
  booktitle={Proceedings of the 34th ACM International Conference on Information and Knowledge Management (CIKM '25)},
  year={2025},
  pages={},
  doi={10.1145/3746252.3760965}
}
```

### LaMP Dataset Citation

This work uses the LaMP benchmark. Please also cite:

```bibtex
@inproceedings{salemi2023lamp,
  title={LaMP: When Large Language Models Meet Personalization},
  author={Salemi, Alireza and Mysore, Sheshera and Bendersky, Michael and Zamani, Hamed},
  booktitle={arXiv preprint arXiv:2304.11406},
  year={2023}
}
```

**LaMP Dataset:** https://lamp-benchmark.github.io/

## License

This project is for research purposes only.

## Contact

For questions or issues, please contact: [your-email]
