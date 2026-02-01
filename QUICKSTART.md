# Quick Start Guide

## 1. Environment Setup (5 minutes)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Configure Your API Token

Replace `YOUR_HF_TOKEN_HERE` in the following files with your actual Hugging Face token:

- `update.py` (line 15)
- `refinement.py` (line 15)
- `profile_test.py` (line 51)
- `run_fusion.py` (line 88)

Or set environment variables:
```bash
export HF_TOKEN="your_token_here"
export HF_HOME="/path/to/hf_cache"
```

Get your token at: https://huggingface.co/settings/tokens

## 3. Download Dataset

**Important:** Dataset is not included. Download LaMP-3 first:

```bash
# 1. Visit https://lamp-benchmark.github.io/download
# 2. Download LaMP-3 dataset
# 3. Place files in datasets/ folder:
#    - time_based_dev_questions.json
#    - time_based_dev_outputs.json
#    - testset.csv
```

## 4. Run Your First Experiment

```bash
# Option 1: Use the example script (easiest)
bash run_example.sh

# Option 2: Run directly with Python
python update.py \
    --model_name "meta-llama/Llama-3.2-3B-Instruct" \
    --tensor_parallel_size 1 \
    --max_refinements 3 \
    --batch_size 16
```

**Expected output:**
- Creates `sequential_refinement/` folder
- Generates profiles for users in the dataset
- Processing time depends on dataset size and GPU

## 5. View Results

```bash
# After the run completes
python evaluation.py --result_dir "sequential_refinement/meta_llama_Llama_3.2_3B_Instruct_sequential_ref3_reviews50"
```

## 6. Creating Sample Dataset (Optional)

If the full dataset is too large, you can create a smaller sample:

```python
import json
import pandas as pd

# Load full data
with open('datasets/time_based_dev_questions.json', 'r') as f:
    questions = json.load(f)

# Take first 50 users
sample_questions = questions[:50]

# Save sample
with open('datasets/time_based_dev_questions_sample.json', 'w') as f:
    json.dump(sample_questions, f)
```

## GPU Requirements

| Model | Min GPU Memory | Recommended GPUs |
|-------|----------------|------------------|
| Llama-3.2-3B | 8GB | 1x RTX 3090 |
| Llama-3.1-8B | 16GB | 2x RTX 3090 (with tensor_parallel_size=2) |
| Qwen2.5-32B | 48GB | 2x A100 40GB |
| Gemma-2-27B | 32GB | 2x RTX A6000 |

## Common Issues

### Issue: "CUDA out of memory"
**Solution:** Reduce `--batch_size` or increase `--tensor_parallel_size`

### Issue: "Model not found"
**Solution:** Check your HF_TOKEN is valid and model access is granted

### Issue: "Prompt file not found"
**Solution:** Make sure you're running from the TRIPLE_CIKM directory

## Example Outputs

### Profile Example (TPB Components)
```json
{
  "attitude": "User has a positive attitude toward children's educational books...",
  "subjective_norm": "User values recommendations from authors and educators...",
  "perceived_behavioral_control": "User finds it easy to discover and purchase books online..."
}
```

### Rating Prediction Example
```json
{
  "explanation": "Based on the profile, user appreciates educational content...",
  "rating": 4.5
}
```

## Next Steps

1. **Experiment with different models**: Try Qwen2.5-32B for better performance
2. **Tune refinement steps**: Test with `--max_refinements 5` or `--max_refinements 7`
3. **Analyze results**: Check `sequential_refinement/` for detailed per-user profiles
4. **Compare approaches**: Run `run_fusion.py` for fusion-based profile generation

## Support

- Check README.md for detailed documentation
- Review code comments in `update.py` for implementation details
- For LaMP dataset questions: https://lamp-benchmark.github.io/
