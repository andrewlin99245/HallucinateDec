# MMAU_Qwen_inf.py Quick Reference

## Summary of Changes

✅ **Removed "Answer with ONLY option letter" constraint**
- Model now generates natural language answers instead of single letters
- Allows for richer, more descriptive responses

✅ **Updated VSV computation**
- VSV2 now uses original problem: `(audio+prompt) - (silent+prompt)`
- Aligns with natural language response generation

✅ **Added built-in evaluation**
- Integrated string matching evaluation based on MMAU standards
- Generates statistics by task, difficulty, and sub-category
- No need for external evaluation script

## Quick Start

### 1. Run inference on MMAU mini (natural answers, no steering):
```bash
python MMAU_Qwen_inf.py
```

### 2. Run with vector steering enabled:
```bash
python MMAU_Qwen_inf.py --enable_vsv
```

### 3. Test on small subset:
```bash
python MMAU_Qwen_inf.py --max_samples 10
```

### 4. Evaluate results:
```bash
python MMAU_Qwen_inf.py --evaluate mmau_evaluation_result.csv
```

### 5. Full pipeline (inference + evaluation):
```bash
python MMAU_Qwen_inf.py --enable_vsv --vsv_lambda 0.075 && \
python MMAU_Qwen_inf.py --evaluate mmau_evaluation_result_lambda0.075.csv
```

## Command-line Arguments

### Inference Arguments
| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--dataset_file` | str | `/work/.../mmau-test-mini.json` | MMAU dataset path |
| `--audio_root_dir` | str | `/work/.../test-mini-audios` | Audio files directory |
| `--output_path` | str | `mmau_evaluation_result.csv` | Output CSV filename |
| `--max_samples` | int | None | Limit samples to process |
| `--verbose` / `-v` | flag | False | Enable detailed logging |

### Steering Arguments
| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--enable_vsv` | flag | False | Enable vector steering |
| `--vsv_lambda` | float | 0.075 | Steering strength |
| `--vsv_beta` | float | 0.0 | Layer-specific multiplier |

### Evaluation Arguments
| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--evaluate` | str | None | CSV file to evaluate (inference skipped) |

## Example Outputs

### After Inference
```
🏁 Inference completed!
  📊 Final accuracy: 71.23% (192/270)
  ⏱️  Total time: 45.2 minutes
  ⚡ Average time per sample: 10.0s
```

### After Evaluation
```
==================================================
Task-wise Accuracy:
==================================================
sound           :  72.50% (58/80)
music           :  65.30% (49/75)
speech          :  80.20% (65/81)

==================================================
Total Accuracy: 71.23% (192/270)
==================================================
```

## Key Features

| Feature | Details |
|---------|---------|
| **Natural Answers** | No constraint to single letters |
| **Flexible Evaluation** | Token-based matching allows natural variations |
| **Task Breakdown** | Separate accuracy for sound/music/speech |
| **Difficulty Analysis** | Separate accuracy for easy/medium/hard |
| **Category Analysis** | Results by sub-category (e.g., "Acoustic Source Inference") |
| **Vector Steering** | Optional VSV enhancement for reducing hallucinations |
| **Built-in Evaluation** | No need for external evaluation script |

## File Output

After running inference:
```
mmau_evaluation_result.csv          (or with custom --output_path)
mmau_evaluation_result_lambda0.075.csv  (if --enable_vsv with custom lambda)
```

CSV format:
```
entry_id, audio_filename, question, choices, answer, response, 
dataset, task, split, category, sub_category, difficulty,
vsv_enabled, vsv_lambda, vsv_beta, is_verbose
```

## Typical Workflow

```bash
# Step 1: Run inference with steering
python MMAU_Qwen_inf.py --enable_vsv --vsv_lambda 0.075

# Step 2: Evaluate results
python MMAU_Qwen_inf.py --evaluate mmau_evaluation_result_lambda0.075.csv

# Step 3: Run comparison without steering
python MMAU_Qwen_inf.py

# Step 4: Evaluate baseline
python MMAU_Qwen_inf.py --evaluate mmau_evaluation_result.csv

# Step 5: Compare results
# Check the printed accuracy differences!
```

## Notes

- **Processing time**: ~10 seconds per sample (with steering), ~5 seconds (without)
- **Full dataset**: 1000 samples × 10s = ~2.8 hours with steering
- **Token-based matching**: Allows natural language variations in answers
- **Vector steering optional**: Run with or without VSV
- **Evaluation is fast**: Can evaluate results repeatedly without re-inference

## Troubleshooting

**Problem**: "Audio file not found"
- Check `--audio_root_dir` points to correct directory
- Verify audio files exist in test-mini-audios or test-audios

**Problem**: Results seem wrong
- Check with `--max_samples 1` to debug single sample
- Use `--verbose` flag for detailed logs

**Problem**: Want to compare with/without steering
- Run twice: once with `--enable_vsv`, once without
- Use `--evaluate` on both outputs to compare

