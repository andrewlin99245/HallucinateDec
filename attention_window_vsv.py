#!/usr/bin/env python3
"""
Compare attention to an audio window using three inference methods:

1) Baseline (no steering).
2) Vector steering with Vp = question + "Given the question, focus on the most relevant part of the audio."
   and Vn = "Focus on the whole audio."
3) Adaptive window steering:
   - Slide a window over audio tokens (window size = half of audio tokens).
   - Using method 1 vs method 2 attentions, find the window with the largest gain in
     attention proportion (method2 - method1).
   - Build Vp = question + "Given the question, focus on the audio from {begin}s to {end}s."
     (Vn still "Focus on the whole audio.")
   - Run steering with that Vp/Vn and compare all three methods.

Outputs:
 - JSON with per-layer raw totals and proportions for the selected window for all methods.
 - Plots comparing mean attention proportion to the selected window across layers/methods.
"""

import os
import json
import argparse
from typing import Dict, List, Tuple
import time

import librosa
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Vector steering utilities
from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook

AUDIO_TOKEN_ID = 151646
MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"

model = None
processor = None


def initialize_model():
    """Load model/processor with eager attention enabled."""
    global model, processor
    config = Qwen2AudioConfig.from_pretrained(MODEL_PATH)
    config.attn_implementation = "eager"
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        config=config,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
    ).eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("✅ Model initialized with eager attention.")


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def build_prompt(question: str, choices: List[str], prefix: str = "") -> str:
    """Construct the prompt with optional postfix (appended after the choices block)."""
    question_text = question.strip()
    option_letters = [chr(ord("A") + i) for i in range(len(choices))]
    option_lines = [f"{letter}. {choice}" for letter, choice in zip(option_letters, choices)]
    options_block = "\n".join(option_lines)
    postfix = f"\n\n{prefix.strip()}" if prefix.strip() else ""
    answer_instruction = f"Answer with ONLY the option letter ({'/'.join(option_letters)})."
    # Postfix goes after the answer instruction
    return f"{question_text}\n\n{options_block}\n\n{answer_instruction}{postfix}"


def format_question_choices(question: str, choices: List[str]) -> str:
    """Format question + choices block without answer instruction (mirrors VSV1 style)."""
    question_text = question.strip()
    option_lines = [f"{chr(ord('A') + i)}. {choice}" for i, choice in enumerate(choices)]
    options_block = "\n".join(option_lines)
    return f"{question_text}\n\n{options_block}"


def build_messages(audio_path: str, prompt: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": audio_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def build_inputs(messages, audio: np.ndarray) -> Dict[str, torch.Tensor]:
    global model, processor
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)
    processed = {}
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            processed[k] = v
            continue
        if k == "input_ids":
            processed[k] = v.to(model.device)
        else:
            processed[k] = v.to(model.device).to(model.dtype)
    return processed


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    return (input_ids == AUDIO_TOKEN_ID).cpu().numpy()


def add_vsv_layers_with_beta(vsv: torch.Tensor, base_lambda: float, beta: float, which_stack: str = "decoder"):
    global model
    layers = get_layers(model, which_stack=which_stack)
    layers, vsv_sliced = _slice_layers_and_vsv(layers, vsv, tar_layers=None)
    handles = []
    for i, blk in enumerate(layers):
        multiplier = 1 + beta if 14 <= i <= 29 else 1 - beta
        layer_lambda = base_lambda * multiplier
        h = blk.register_forward_hook(_make_vsv_hook(vsv_sliced[i], layer_lambda, layer_idx=i))
        handles.append(h)
    if not hasattr(model, "_vsv_handles"):
        model._vsv_handles = []
    model._vsv_handles.extend(handles)


def compute_vsv(audio_path: str, vp_prompt: str, vn_prompt: str) -> torch.Tensor:
    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    pos_inputs = build_inputs(build_messages(audio_path, vp_prompt), audio=audio)
    neg_inputs = build_inputs(build_messages(audio_path, vn_prompt), audio=audio)
    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list)
        vsv = vsv.to(model.device)
    return vsv


def run_forward(audio_path: str, prompt: str, apply_vsv: bool = False, vsv: torch.Tensor = None,
                vsv_lambda: float = 0.075, vsv_beta: float = 0.0) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    inputs = build_inputs(build_messages(audio_path, prompt), audio=audio)

    applied = False
    if apply_vsv and vsv is not None:
        add_vsv_layers_with_beta(vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
        applied = True

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    if applied:
        remove_vsv_layers(model, which_stack="decoder")

    attn_dict = {}
    if hasattr(output, "attentions") and output.attentions is not None:
        for layer_idx, attn in enumerate(output.attentions):
            attn_dict[f"layer_{layer_idx}"] = attn.detach().cpu()

    audio_mask = identify_audio_tokens(inputs["input_ids"])
    return attn_dict, audio_mask


def run_generate(audio_path: str, prompt: str, apply_vsv: bool = False, vsv: torch.Tensor = None,
                 vsv_lambda: float = 0.075, vsv_beta: float = 0.0, max_new_tokens: int = 5) -> str:
    """Generate output text (option letter) with optional VSV applied."""
    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    inputs = build_inputs(build_messages(audio_path, prompt), audio=audio)

    applied = False
    if apply_vsv and vsv is not None:
        add_vsv_layers_with_beta(vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
        applied = True

    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    if applied:
        remove_vsv_layers(model, which_stack="decoder")

    # Strip the prompt tokens
    gen_only = gen_ids[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(gen_only, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return decoded


def parse_choice_from_generation(text: str, choices: List[str]) -> Tuple[str, str]:
    """
    Extract choice letter and corresponding answer text from generation.
    Falls back to choice text matching, then first choice.
    """
    valid_letters = [chr(ord("A") + i) for i in range(len(choices))]
    valid_set = set(valid_letters)
    text_clean = text.strip()
    text_upper = text_clean.upper()

    # Exact single-letter match
    if text_upper in valid_set:
        letter = text_upper
    else:
        # Simple regex-style patterns (inline, no re import)
        letter = ""
        for ch in text_upper:
            if ch in valid_set:
                letter = ch
                break

    if letter:
        idx = ord(letter) - ord("A")
        if 0 <= idx < len(choices):
            return letter, str(choices[idx])

    # Try choice text substring match
    text_lower = text_clean.lower()
    for i, choice in enumerate(choices):
        if str(choice).lower() in text_lower:
            letter = chr(ord("A") + i)
            return letter, str(choice)

    # Default to first
    return "A", str(choices[0])


def precompute_col_sums(attn_dict: Dict[str, torch.Tensor], query_mask: np.ndarray = None) -> Dict[str, np.ndarray]:
    """
    Precompute per-layer column sums of mean attention (for fast window scoring).
    If query_mask is provided (boolean array over sequence length), only those queries
    are used (e.g., text→audio instead of all→audio).
    """
    col_sums = {}
    for layer_name, attn in attn_dict.items():
        # attn: (batch, heads, q_len, k_len)
        attn_mean_heads = attn.mean(dim=0)  # (heads, q, k)
        if query_mask is not None and len(query_mask) == attn_mean_heads.shape[1]:
            q_mask = torch.as_tensor(query_mask, dtype=torch.bool, device=attn_mean_heads.device)
            attn_mean_heads = attn_mean_heads[:, q_mask, :]
        attn_avg = attn_mean_heads.mean(dim=0)  # (q_sel, k_len)
        col_sums[layer_name] = attn_avg.sum(dim=0).cpu().numpy()  # sum over selected queries
    return col_sums


def compute_window_metrics_cols(col_sums: Dict[str, np.ndarray], audio_positions: np.ndarray,
                                window_indices: np.ndarray) -> Dict[str, Dict]:
    """Return per-layer totals and proportions to the window using precomputed column sums."""
    results = {}
    if not col_sums or len(window_indices) == 0:
        return results

    for layer_name, col_sum in col_sums.items():
        total_to_window = float(col_sum[window_indices].sum())
        total_to_audio = float(col_sum[audio_positions].sum()) if len(audio_positions) else 0.0
        proportion = total_to_window / total_to_audio if total_to_audio > 0 else 0.0
        results[layer_name] = {
            "total_to_window": total_to_window,
            "total_to_audio": total_to_audio,
            "proportion": proportion,
        }
    return results


def find_best_window(audio_positions: np.ndarray, duration_sec: float,
                     base_cols: Dict[str, np.ndarray], focus_cols: Dict[str, np.ndarray]) -> Tuple[int, int, float, float, Dict[str, float]]:
    """Slide a half-length window and find the window with max proportion gain (focus - base)."""
    if len(audio_positions) == 0:
        return 0, 0, 0.0, 0.0, {}

    window_size = max(1, len(audio_positions) // 2)
    best_gain = -1e9
    best_start = 0

    layer_names = list(base_cols.keys())
    per_layer_gain = {ln: 0.0 for ln in layer_names}

    # Precompute total attention to all audio tokens per layer
    base_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in base_cols.items()}
    focus_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in focus_cols.items()}

    for start in range(0, len(audio_positions) - window_size + 1):
        end = start + window_size
        window_idx = audio_positions[start:end]

        base_props = []
        focus_props = []
        current_layer_gain = {}

        for ln in layer_names:
            b_cols = base_cols[ln]
            f_cols = focus_cols[ln]
            b_total_audio = base_total_audio.get(ln, 0.0)
            f_total_audio = focus_total_audio.get(ln, 0.0)
            b_win = float(b_cols[window_idx].sum())
            f_win = float(f_cols[window_idx].sum())
            b_prop = b_win / b_total_audio if b_total_audio > 0 else 0.0
            f_prop = f_win / f_total_audio if f_total_audio > 0 else 0.0
            base_props.append(b_prop)
            focus_props.append(f_prop)
            current_layer_gain[ln] = f_prop - b_prop

        if not base_props or not focus_props:
            continue

        gain = float(np.mean(focus_props) - np.mean(base_props))
        if gain > best_gain:
            best_gain = gain
            best_start = start
            per_layer_gain = current_layer_gain

    best_end = best_start + window_size
    num_audio_tokens = len(audio_positions)
    begin_sec = (best_start / num_audio_tokens) * duration_sec
    end_sec = (best_end / num_audio_tokens) * duration_sec
    return best_start, best_end, begin_sec, end_sec, per_layer_gain


def aggregate_method(metric_list: List[Dict[str, Dict]]) -> Dict[int, Dict[str, float]]:
    """Aggregate per-layer totals/proportions (mean across samples)."""
    agg = {}
    for metrics in metric_list:
        for layer_name, m in metrics.items():
            layer_idx = int(layer_name.split("_")[1])
            if layer_idx not in agg:
                agg[layer_idx] = {"total_to_window": [], "proportion": []}
            agg[layer_idx]["total_to_window"].append(m.get("total_to_window", 0.0))
            agg[layer_idx]["proportion"].append(m.get("proportion", 0.0))

    result = {}
    for layer_idx, vals in agg.items():
        result[layer_idx] = {
            "total_to_window_mean": float(np.mean(vals["total_to_window"])) if vals["total_to_window"] else 0.0,
            "proportion_mean": float(np.mean(vals["proportion"])) if vals["proportion"] else 0.0,
        }
    return result


def plot_proportions(baseline: Dict[int, Dict[str, float]], focus: Dict[int, Dict[str, float]],
                     adaptive: Dict[int, Dict[str, float]], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    layers = sorted(set(baseline.keys()) | set(focus.keys()) | set(adaptive.keys()))
    base_vals = [baseline.get(l, {}).get("proportion_mean", 0.0) for l in layers]
    focus_vals = [focus.get(l, {}).get("proportion_mean", 0.0) for l in layers]
    adapt_vals = [adaptive.get(l, {}).get("proportion_mean", 0.0) for l in layers]

    plt.figure(figsize=(12, 6))
    plt.plot(layers, base_vals, "o-", label="Baseline", linewidth=2)
    plt.plot(layers, focus_vals, "s-", label="Focus most relevant (VSV)", linewidth=2)
    plt.plot(layers, adapt_vals, "^-", label="Adaptive window (VSV)", linewidth=2)
    plt.xlabel("Layer Index")
    plt.ylabel("Mean attention proportion to selected window")
    plt.title("Attention to Selected Window Across Methods")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.legend()
    plt.savefig(os.path.join(output_dir, "window_attention_proportions.png"), dpi=150, bbox_inches="tight")
    plt.close()


def tokenize_simple(text: str) -> set:
    """Tokenize to lowercase word tokens (simple regex-free split on alnum)."""
    import re
    return set(re.findall(r"\b\w+\b", str(text).lower()))


def string_match(answer: str, prediction: str, choices: List[str]) -> bool:
    """
    Token-level match similar to MMAU_Qwen_inf:
    1) all tokens of answer in prediction
    2) prediction does not contain tokens from incorrect choices (excluding shared words)
    """
    prediction_tokens = tokenize_simple(prediction)
    answer_tokens = tokenize_simple(answer)
    if not prediction_tokens:
        return False

    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize_simple(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)

    cond1 = answer_tokens.issubset(prediction_tokens)
    cond2 = prediction_tokens.isdisjoint(incorrect_tokens)
    return cond1 and cond2


def main(args):
    initialize_model()
    dataset_path = args.dataset_file
    audio_root = args.audio_root_dir
    start_time = time.time()

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if args.max_samples and args.max_samples < len(dataset):
        dataset = dataset[: args.max_samples]
    print(f"🔢 Processing {len(dataset)} samples")

    baseline_aggs = []
    focus_aggs = []
    adaptive_aggs = []
    window_records = []
    acc = {
        "baseline": {"correct": 0, "total": 0},
        "focus_vsv": {"correct": 0, "total": 0},
        "adaptive_vsv": {"correct": 0, "total": 0},
    }

    total_samples = len(dataset)
    for idx, sample in enumerate(tqdm(dataset, desc="Samples")):
        audio_rel = sample["audio_id"].lstrip("./")
        candidates = [
            os.path.join(audio_root, audio_rel),
            os.path.join(audio_root, os.path.basename(audio_rel)),
            os.path.join(os.path.dirname(audio_root), audio_rel),
        ]
        audio_path = next((p for p in candidates if os.path.exists(p)), None)
        if audio_path is None:
            print(f"⚠️ Missing audio: {audio_rel}")
            continue

        question = sample["question"]
        choices = sample["choices"]
        prompt_base = build_prompt(question, choices)
        mc_block = format_question_choices(question, choices)

        # Baseline
        attn_base, audio_mask = run_forward(audio_path, prompt_base, apply_vsv=False)
        audio_positions = np.where(audio_mask[0])[0]
        text_positions = np.where(~audio_mask[0])[0]
        if len(audio_positions) == 0:
            print(f"⚠️ No audio tokens found for {audio_path}")
            continue

        if len(text_positions) == 0:
            print(f"⚠️ No text tokens found for {audio_path}")
            continue

        base_cols = precompute_col_sums(attn_base, query_mask=(~audio_mask[0]))

        # Method 2 VSV (most relevant) - align with VSV1 style
        vp_focus = f"{mc_block}\nGiven the question, focus on the most relevant parts of the audio."
        print(vp_focus)
        vn_whole = "Focus on the audio."
        try:
            vsv_focus = compute_vsv(audio_path, vp_focus, vn_whole)
            attn_focus, _ = run_forward(audio_path, prompt_base, apply_vsv=True, vsv=vsv_focus,
                                        vsv_lambda=args.vsv_lambda, vsv_beta=args.vsv_beta)
            focus_cols = precompute_col_sums(attn_focus, query_mask=(~audio_mask[0]))
        except Exception as e:
            print(f"⚠️ VSV (relevant focus) failed for {audio_path}: {e}")
            continue

        # Best window based on proportion gain
        audio_positions = np.where(audio_mask[0])[0]
        duration_sec = 0.0
        if len(audio_positions) > 0:
            # derive duration from audio length
            audio_arr, _ = librosa.load(audio_path, sr=16000)
            audio_arr = _ensure_mono(np.array(audio_arr, dtype=np.float32))
            duration_sec = len(audio_arr) / 16000.0 if len(audio_arr) > 0 else 0.0

        start_idx, end_idx, begin_sec, end_sec, layer_gain = find_best_window(
            audio_positions, duration_sec, base_cols, focus_cols
        )
        window_idx = audio_positions[start_idx:end_idx] if len(audio_positions) else np.array([], dtype=int)

        # Method 3 VSV with adaptive window prompt (VSV1 style, time-bound)
        #vp_window = f"{mc_block}\nGiven the question, focus on the audio from {begin_sec:.2f}s to {end_sec:.2f}s."
        vp_window = f"Focus on the audio from {begin_sec:.2f}s to {end_sec:.2f}s."
        try:
            vsv_window = compute_vsv(audio_path, vp_window, vn_whole)
            attn_window, _ = run_forward(audio_path, prompt_base, apply_vsv=True, vsv=vsv_window,
                                         vsv_lambda=args.vsv_lambda, vsv_beta=args.vsv_beta)
            window_cols = precompute_col_sums(attn_window, query_mask=(~audio_mask[0]))
        except Exception as e:
            print(f"⚠️ VSV (adaptive window) failed for {audio_path}: {e}")
            continue

        # Metrics for selected window
        base_metrics = compute_window_metrics_cols(base_cols, audio_positions, window_idx)
        focus_metrics = compute_window_metrics_cols(focus_cols, audio_positions, window_idx)
        window_metrics = compute_window_metrics_cols(window_cols, audio_positions, window_idx)

        baseline_aggs.append(base_metrics)
        focus_aggs.append(focus_metrics)
        adaptive_aggs.append(window_metrics)

        window_records.append({
            "audio_id": sample["audio_id"],
            "window_token_start": int(start_idx),
            "window_token_end": int(end_idx),
            "window_begin_sec": begin_sec,
            "window_end_sec": end_sec,
            "layer_gain": layer_gain,
        })

        # Accuracy: generate for each method using same prompt_base
        gt_raw = str(sample.get("answer", "")).strip()
        if gt_raw:
            # Baseline
            pred_text = run_generate(audio_path, prompt_base, apply_vsv=False,
                                     max_new_tokens=args.max_new_tokens)
            pred_letter, pred_answer = parse_choice_from_generation(pred_text, choices)
            acc["baseline"]["total"] += 1
            acc["baseline"]["correct"] += int(string_match(gt_raw, pred_text, choices) or
                                              string_match(gt_raw, pred_answer, choices))
            print(f"[{idx+1}] Baseline response: {pred_text.strip()} -> {pred_letter} ({pred_answer})")

            # Focus VSV
            pred_text = run_generate(audio_path, prompt_base, apply_vsv=True, vsv=vsv_focus,
                                     vsv_lambda=args.vsv_lambda, vsv_beta=args.vsv_beta,
                                     max_new_tokens=args.max_new_tokens)
            pred_letter, pred_answer = parse_choice_from_generation(pred_text, choices)
            acc["focus_vsv"]["total"] += 1
            acc["focus_vsv"]["correct"] += int(string_match(gt_raw, pred_text, choices) or
                                               string_match(gt_raw, pred_answer, choices))
            print(f"[{idx+1}] Focus VSV response: {pred_text.strip()} -> {pred_letter} ({pred_answer})")

            # Adaptive VSV
            pred_text = run_generate(audio_path, prompt_base, apply_vsv=True, vsv=vsv_window,
                                     vsv_lambda=args.vsv_lambda, vsv_beta=args.vsv_beta,
                                     max_new_tokens=args.max_new_tokens)
            pred_letter, pred_answer = parse_choice_from_generation(pred_text, choices)
            acc["adaptive_vsv"]["total"] += 1
            acc["adaptive_vsv"]["correct"] += int(string_match(gt_raw, pred_text, choices) or
                                                  string_match(gt_raw, pred_answer, choices))
            print(f"[{idx+1}] Adaptive VSV response: {pred_text.strip()} -> {pred_letter} ({pred_answer})")

        # Progress print similar to MMAU_Qwen_inf
        if ((idx + 1) % 50 == 0) or (idx + 1 == total_samples):
            elapsed = time.time() - start_time
            stats = {k: (v["correct"], v["total"], (v["correct"] / v["total"] * 100) if v["total"] else 0.0)
                     for k, v in acc.items()}
            print(f"Progress {idx+1}/{total_samples} | "
                  f"Baseline {stats['baseline'][2]:.1f}% ({stats['baseline'][0]}/{stats['baseline'][1]}) | "
                  f"Focus VSV {stats['focus_vsv'][2]:.1f}% ({stats['focus_vsv'][0]}/{stats['focus_vsv'][1]}) | "
                  f"Adaptive VSV {stats['adaptive_vsv'][2]:.1f}% ({stats['adaptive_vsv'][0]}/{stats['adaptive_vsv'][1]}) | "
                  f"Elapsed {elapsed/60:.1f}m")

    # Aggregate across samples
    baseline_mean = aggregate_method(baseline_aggs)
    focus_mean = aggregate_method(focus_aggs)
    adaptive_mean = aggregate_method(adaptive_aggs)

    os.makedirs(args.output_dir, exist_ok=True)
    results = {
        "baseline": baseline_mean,
        "focus_vsv": focus_mean,
        "adaptive_window_vsv": adaptive_mean,
        "windows": window_records,
        "accuracy": {
            k: {"correct": v["correct"], "total": v["total"],
                "accuracy": (v["correct"] / v["total"]) if v["total"] > 0 else 0.0}
            for k, v in acc.items()
        },
        "vsv_params": {"vsv_lambda": args.vsv_lambda, "vsv_beta": args.vsv_beta},
    }
    with open(os.path.join(args.output_dir, "window_attention_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    plot_proportions(baseline_mean, focus_mean, adaptive_mean, args.output_dir)
    print(f"✅ Done. Results saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare attention with baseline, focus VSV, and adaptive window VSV.")
    parser.add_argument("--dataset_file", type=str,
                        default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
                        help="Path to dataset JSON")
    parser.add_argument("--audio_root_dir", type=str,
                        default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
                        help="Directory containing audio files")
    parser.add_argument("--output_dir", type=str, default="attention_window_vsv_results",
                        help="Output directory")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--vsv_lambda", type=float, default=0.075, help="Base lambda for VSV")
    parser.add_argument("--vsv_beta", type=float, default=0.0, help="Layer scaling factor for VSV")
    parser.add_argument("--max_new_tokens", type=int, default=5, help="Max new tokens for generation/accuracy")
    args = parser.parse_args()
    main(args)
