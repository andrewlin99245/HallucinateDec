# MMAU_Qwen_inf.py Modifications

## Changes Made

### 1. Removed "Answer with ONLY option letter" Constraint
- **Original behavior**: Added constraint `"Answer with ONLY the option letter (A/B/C/D)."` to the prompt
- **New behavior**: Uses original problem statement without forcing single-letter answer format
- **Benefit**: Allows model to generate more natural, descriptive answers

**Code Change (line 287-294)**:
```python
# Before
modified_prompt = f"{formatted_prompt} Answer with ONLY the option letter ({option_letters})."

# After  
messages = [
    {"role": "user", "content": [
        {"type": "audio", "audio_url": audio_path},
        {"type": "text", "text": formatted_prompt},
    ]},
]
```

### 2. Updated VSV Computation
- Changed VSV2 from `(audio+inference_prompt)-(silent+inference_prompt)` to `(audio+prompt)-(silent+prompt)`
- This aligns with using the original problem without the "Answer ONLY" constraint
- VSV1 still uses focused prompt: `(audio+vp_prompt)-(audio+vn_prompt)`

### 3. Added Evaluation Module
Integrated the MMAU evaluation code directly into the script:

**New Functions**:
- `string_match(answer, prediction, choices)`: Evaluates if prediction matches answer using tokenization
  - Condition 1: All tokens of answer are in prediction
  - Condition 2: Prediction doesn't contain tokens from wrong choices
  
- `evaluate_results(csv_path)`: Evaluates CSV results and outputs statistics by:
  - Task (sound, music, speech)
  - Difficulty (easy, medium, hard)
  - Sub-category

**New Command-line Argument**:
- `--evaluate`: Path to CSV results file for standalone evaluation (skips inference)

## Usage

### Standard inference with natural answers (no letter constraint):
```bash
python MMAU_Qwen_inf.py
```

### With vector steering enabled:
```bash
python MMAU_Qwen_inf.py --enable_vsv --vsv_lambda 0.075
```

### Limited samples (for testing):
```bash
python MMAU_Qwen_inf.py --max_samples 10
```

### Evaluate existing results:
```bash
python MMAU_Qwen_inf.py --evaluate mmau_evaluation_result.csv
```

### Full example with steering:
```bash
python MMAU_Qwen_inf.py \
  --enable_vsv \
  --vsv_lambda 0.075 \
  --vsv_beta 0.0 \
  --max_samples 100 \
  --output_path results_with_steering.csv
```

## Evaluation Output

The evaluation provides:
- **Task-wise Accuracy**: Results broken down by sound/music/speech tasks
- **Difficulty-wise Accuracy**: Results by easy/medium/hard difficulty levels
- **Sub-category-wise Accuracy**: Results by specific subcategories (e.g., "Acoustic Source Inference")
- **Total Accuracy**: Overall accuracy across all samples

Example output:
```
==================================================
Task-wise Accuracy:
==================================================
sound           :  72.50% (58/80)
music           :  65.30% (49/75)
speech          :  80.20% (65/81)

==================================================
Difficulty-wise Accuracy:
==================================================
easy            :  85.50% (94/110)
medium          :  68.90% (62/90)
hard            :  58.20% (36/62)

==================================================
Total Accuracy: 71.23% (192/270)
==================================================
```

## Key Differences from Original

| Aspect | Original | Modified |
|--------|----------|----------|
| Answer Format | Constrained to single letter | Natural language (may contain multiple words) |
| VSV Inference Prompt | With "Answer ONLY" constraint | Original problem without constraint |
| Evaluation | External script needed | Built-in with `--evaluate` flag |
| Flexibility | Rigid format | More flexible, better for analysis |

## Notes

1. The evaluation function uses **string matching** not exact match
   - Allows for flexibility in how the answer is phrased
   - Matches based on token overlap with correct answer

2. Default parameters remain the same:
   - `vsv_lambda`: 0.075
   - `vsv_beta`: 0.0
   - `dataset`: MMAU mini (1000 samples)

3. Output CSV format unchanged - contains all original fields plus evaluation results

4. Can now run: `python MMAU_Qwen_inf.py --enable_vsv && python MMAU_Qwen_inf.py --evaluate mmau_evaluation_result_lambda0.075.csv`
