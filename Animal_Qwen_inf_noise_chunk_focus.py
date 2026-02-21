#!/usr/bin/env python3
"""
Animal sound attention analysis with two VSV methods.
Based on MMAU_Qwen_inf_noise_chunk_focus.py, adapted for the Animal dataset.

Runs two methods per audio sample and compares attention overlap:
  Method A (generic): vp_prompt = "Focus on the meaningful part of the audio."
  Method B (label-aware): vp_prompt = "Focus on the part of the audio with sound of {label}."

Dataset: /work/andrew99245/audios/sdata/Animal/
  - metadata.csv with columns: file, attribute_label, ...
  - audio/ directory with 500 wav files named like dog28.wav, cat3.wav, etc.
"""

import os
import csv
import json
import argparse
import re
import torch
import librosa
import time
import random
import numpy as np
from typing import Dict, Optional, Tuple
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Import vector steering modules
from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook

AUDIO_TOKEN_ID = 151646
GENERIC_VP_PROMPT = "Focus on the meaningful part of the audio."
VN_PROMPT = "Focus on the entire audio."

# Global variables for model and processor


def initialize_model():
    """Initialize the model and processor globally"""
    global model, processor

    MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"

    print("Initializing model...")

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

    print("Model initialization complete!")


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to mono by averaging channels."""
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def _add_noise_padding(audio: np.ndarray) -> np.ndarray:
    """
    Prefix and suffix audio with noise whose combined duration is 2x the
    original audio length (1x before, 1x after). Noise energy is scaled
    to match the original audio energy.
    """
    if audio.size == 0:
        return audio

    audio = np.asarray(audio, dtype=np.float32)
    original_len = audio.shape[-1]
    if original_len == 0:
        return audio

    total_noise = np.random.normal(0.0, 1.0, 2 * original_len).astype(np.float32)

    # Scale noise so its average energy per sample matches the original audio
    audio_energy_per_sample = float(np.sum(np.square(audio))) / original_len
    noise_energy_per_sample = float(np.sum(np.square(total_noise))) / (2 * original_len)
    scale = np.sqrt(audio_energy_per_sample / noise_energy_per_sample)
    total_noise *= scale

    noise1 = total_noise[:original_len]
    noise2 = total_noise[original_len:]
    return np.concatenate([noise1, audio, noise2]).astype(np.float32)


def load_audio_variants(audio_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load mono 16k audio and return both raw and noise-padded versions."""
    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    padded_audio = _add_noise_padding(audio)
    return audio, padded_audio


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    """Return boolean mask for audio tokens in the input sequence."""
    return (input_ids == AUDIO_TOKEN_ID).cpu().numpy()


def precompute_col_sums(attn_dict: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    """Precompute per-layer column sums of mean attention for efficient window scoring."""
    col_sums = {}
    for layer_name, attn in attn_dict.items():
        attn_avg = attn.mean(dim=0).mean(dim=0)  # (seq_len, seq_len)
        col_sums[layer_name] = attn_avg.sum(dim=0).cpu().numpy()  # sum over queries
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


def find_best_window(audio_positions: np.ndarray, base_cols: Dict[str, np.ndarray],
                     focus_cols: Dict[str, np.ndarray]) -> Tuple[int, int, float, Dict[str, float]]:
    """
    Slide a half-length window and find the window with max proportion gain (focus - base).
    """
    if len(audio_positions) == 0:
        return 0, 0, 0.0, {}

    window_size = max(1, len(audio_positions) // 3)
    layer_names = list(base_cols.keys())

    base_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in base_cols.items()}
    focus_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in focus_cols.items()}

    best_gain = -1e9
    best_start = 0
    best_layer_gain: Dict[str, float] = {}
    for start in range(0, len(audio_positions) - window_size + 1):
        end = start + window_size
        window_idx = audio_positions[start:end]

        base_props = []
        focus_props = []
        layer_gain = {}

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
            layer_gain[ln] = f_prop - b_prop

        if not base_props:
            continue

        gain = float(np.mean(focus_props) - np.mean(base_props))
        if gain > best_gain:
            best_gain = gain
            best_start = start
            best_layer_gain = layer_gain

    best_end = best_start + window_size
    if best_gain == -1e9:
        best_gain = 0.0
    return best_start, best_end, best_gain, best_layer_gain


def compute_overlap_percentage(audio_positions: np.ndarray, original_start: int, original_len: int,
                               window_start: int, window_end: int) -> Dict[str, float]:
    """Compute overlap stats between selected window and the estimated original-audio segment."""
    if len(audio_positions) == 0 or original_len <= 0:
        return {
            "overlap_tokens": 0,
            "original_token_count": int(original_len),
            "window_token_count": max(0, window_end - window_start),
            "original_start_index": int(original_start),
            "window_start_index": int(window_start),
            "window_end_index": int(window_end),
            "overlap_pct": 0.0,
        }

    n = len(audio_positions)
    window_start = max(0, min(window_start, n))
    window_end = max(window_start, min(window_end, n))
    window_len = window_end - window_start

    original_start = max(0, min(original_start, n))
    original_end = max(original_start, min(original_start + int(original_len), n))
    orig_len = original_end - original_start

    overlap_len = max(0, min(window_end, original_end) - max(window_start, original_start))
    overlap_pct = (overlap_len / orig_len * 100) if orig_len > 0 else 0.0
    return {
        "overlap_tokens": overlap_len,
        "original_token_count": orig_len,
        "window_token_count": window_len,
        "original_start_index": int(original_start),
        "window_start_index": int(window_start),
        "window_end_index": int(window_end),
        "overlap_pct": overlap_pct,
    }


def build_messages(include_audio: bool, wav_path: str, prompt: str):
    """Build messages for VSV computation"""
    base = []
    if include_audio:
        base.append({
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": wav_path},
                {"type": "text", "text": prompt},
            ],
        })
    else:
        base.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
            ],
        })
    return base


def build_inputs(messages, audio=None, sr=16000):
    """Build model inputs from messages"""
    global processor, model
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if audio is None:
        inputs = processor(
            text=prompt,
            return_tensors="pt",
            padding=True,
        )
    else:
        inputs = processor(
            text=prompt,
            audio=[audio],
            sampling_rate=sr,
            return_tensors="pt",
            padding=True,
        )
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


def compute_vsv_for_audio(audio_path, vp_prompt, audio_override: Optional[np.ndarray] = None):
    """
    Compute VSV using contrast pair:
    VSV = (audio + vp_prompt) - (audio + vn_prompt)
    """
    global model, processor

    if audio_override is not None:
        audio = np.asarray(audio_override, dtype=np.float32)
    else:
        audio, _ = librosa.load(audio_path, sr=16000)
        audio = _ensure_mono(np.array(audio, dtype=np.float32))
        audio = _add_noise_padding(audio)

    messages_pos = build_messages(include_audio=True, wav_path=audio_path, prompt=vp_prompt)
    pos_inputs = build_inputs(messages_pos, audio=audio, sr=16000)

    messages_neg = build_messages(include_audio=True, wav_path=audio_path, prompt=VN_PROMPT)
    neg_inputs = build_inputs(messages_neg, audio=audio, sr=16000)

    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list)
        vsv = vsv.to(model.device)

    return vsv


def add_vsv_layers_with_beta(model, vsv, base_lambda, beta, which_stack="decoder"):
    """
    Add VSV layers with layer-specific steering strength based on beta parameter.
    Layers 14-29: multiplier = (1 + beta)
    Other layers: multiplier = (1 - beta)
    """
    layers = get_layers(model, which_stack=which_stack)
    layers, vsv = _slice_layers_and_vsv(layers, vsv, tar_layers=None)

    handles = []
    for i, blk in enumerate(layers):
        if 14 <= i <= 29:
            multiplier = 1 + beta
        else:
            multiplier = 1 - beta

        layer_lambda = base_lambda * multiplier
        h = blk.register_forward_hook(_make_vsv_hook(vsv[i], layer_lambda, layer_idx=i))
        handles.append(h)

    if not hasattr(model, "_vsv_handles"):
        model._vsv_handles = []
    model._vsv_handles.extend(handles)


def run_forward_with_attn(audio_path: str, prompt: str, audio_array: np.ndarray,
                          apply_vsv: bool = False, vsv: Optional[torch.Tensor] = None,
                          vsv_lambda: float = 0.05, vsv_beta: float = 0.0) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
    """Run a forward pass with optional VSV and return attentions plus audio mask."""
    global model
    messages = build_messages(include_audio=True, wav_path=audio_path, prompt=prompt)
    inputs = build_inputs(messages, audio=audio_array, sr=16000)

    applied = False
    if apply_vsv and vsv is not None:
        add_vsv_layers_with_beta(model, vsv=vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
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


def analyze_attention_change(audio_path: str, prompt: str, padded_audio: np.ndarray,
                             vsv: Optional[torch.Tensor], vsv_lambda: float, vsv_beta: float) -> Dict:
    """
    Find the chunk with the largest proportion change between baseline and VSV attention,
    and compute its overlap with the original audio segment.
    """
    if padded_audio is None or padded_audio.size == 0:
        return {}

    # Baseline attention
    attn_base, audio_mask = run_forward_with_attn(
        audio_path, prompt, padded_audio, apply_vsv=False, vsv=None, vsv_lambda=vsv_lambda, vsv_beta=vsv_beta
    )
    audio_positions = np.where(audio_mask[0])[0]
    base_cols = precompute_col_sums(attn_base)

    # Focus/VSV attention
    focus_cols = base_cols
    if vsv is not None:
        attn_focus, _ = run_forward_with_attn(
            audio_path, prompt, padded_audio, apply_vsv=True, vsv=vsv, vsv_lambda=vsv_lambda, vsv_beta=vsv_beta
        )
        focus_cols = precompute_col_sums(attn_focus)

    # Original span assumption: total = 3x original (1x noise + 1x audio + 1x noise),
    # so original audio is the middle third.
    total_tokens = len(audio_positions)
    orig_token_len = total_tokens // 3
    original_start_idx = (total_tokens - orig_token_len) // 2 if total_tokens > 0 else 0

    start_idx, end_idx, best_gain, layer_gain = find_best_window(
        audio_positions, base_cols, focus_cols
    )
    window_idx = audio_positions[start_idx:end_idx] if len(audio_positions) else np.array([], dtype=int)

    base_metrics = compute_window_metrics_cols(base_cols, audio_positions, window_idx)
    focus_metrics = compute_window_metrics_cols(focus_cols, audio_positions, window_idx)
    base_prop_mean = float(np.mean([m["proportion"] for m in base_metrics.values()])) if base_metrics else 0.0
    focus_prop_mean = float(np.mean([m["proportion"] for m in focus_metrics.values()])) if focus_metrics else 0.0

    overlap_stats = compute_overlap_percentage(audio_positions, original_start_idx, orig_token_len, start_idx, end_idx)
    duration_sec = len(padded_audio) / 16000.0 if len(padded_audio) > 0 else 0.0
    begin_sec = (start_idx / len(audio_positions) * duration_sec) if len(audio_positions) > 0 else 0.0
    end_sec = (end_idx / len(audio_positions) * duration_sec) if len(audio_positions) > 0 else 0.0

    return {
        "window_token_start": int(start_idx),
        "window_token_end": int(end_idx),
        "window_token_size": int(max(0, end_idx - start_idx)),
        "audio_token_count": int(len(audio_positions)),
        "original_audio_token_count": int(orig_token_len),
        "window_begin_sec": begin_sec,
        "window_end_sec": end_sec,
        "padded_duration_sec": duration_sec,
        "base_proportion_mean": base_prop_mean,
        "focus_proportion_mean": focus_prop_mean,
        "proportion_change_mean": focus_prop_mean - base_prop_mean,
        "mean_gain": best_gain,
        "layer_gain": {k: float(v) for k, v in layer_gain.items()},
        "overlap": overlap_stats,
    }


def run_single_method(audio_path: str, padded_audio: np.ndarray, vp_prompt: str,
                      vsv_lambda: float, vsv_beta: float) -> Dict:
    """Run VSV computation + attention analysis for one method.
    The vp_prompt is used both for VSV computation and as the inference prompt
    for attention forward passes."""
    vsv = compute_vsv_for_audio(audio_path, vp_prompt, audio_override=padded_audio)
    result = analyze_attention_change(
        audio_path=audio_path,
        prompt=vp_prompt,
        padded_audio=padded_audio,
        vsv=vsv,
        vsv_lambda=vsv_lambda,
        vsv_beta=vsv_beta,
    )
    return result


def load_animal_dataset(metadata_path: str, audio_dir: str):
    """Load Animal dataset from metadata CSV."""
    print(f"Loading Animal dataset from: {metadata_path}")

    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    samples = []
    with open(metadata_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            audio_filename = row['file']
            audio_path = os.path.join(audio_dir, audio_filename)
            samples.append({
                'audio_filename': audio_filename,
                'audio_path': audio_path,
                'label': row['attribute_label'],
            })

    print(f"Loaded {len(samples)} samples")
    return samples


def main(args):
    vsv_lambda = args.vsv_lambda
    vsv_beta = args.vsv_beta

    print(f"VSV lambda: {vsv_lambda}, beta: {vsv_beta}")
    print(f"Method A: vp_prompt = \"{GENERIC_VP_PROMPT}\"")
    print(f"Method B: vp_prompt = \"Focus on the sound of {{label}}.\"")

    # Load dataset
    dataset_samples = load_animal_dataset(args.metadata_path, args.audio_dir)

    random.shuffle(dataset_samples)

    if args.max_samples and args.max_samples < len(dataset_samples):
        dataset_samples = dataset_samples[:args.max_samples]
        print(f"Limited to {args.max_samples} samples")

    total_samples = len(dataset_samples)
    print(f"Processing {total_samples} samples")

    initialize_model()

    records = []
    start_time = time.time()

    for idx, sample in enumerate(tqdm(dataset_samples, desc="Processing", unit="sample")):
        audio_path = sample["audio_path"]
        label = sample["label"]
        audio_filename = sample["audio_filename"]
        print(label)
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found: {audio_path}")
            continue

        try:
            _, padded_audio = load_audio_variants(audio_path)

            # Method A: generic prompt (used for both VSV and inference)
            result_a = run_single_method(
                audio_path, padded_audio,
                vp_prompt=GENERIC_VP_PROMPT,
                vsv_lambda=vsv_lambda, vsv_beta=vsv_beta,
            )

            # Method B: label-aware prompt (used for both VSV and inference)
            label_vp_prompt = f"Focus on the sound of {label}."
            result_b = run_single_method(
                audio_path, padded_audio,
                vp_prompt=label_vp_prompt,
                vsv_lambda=vsv_lambda, vsv_beta=vsv_beta,
            )

            record = {
                "audio_filename": audio_filename,
                "label": label,
                "method_a_overlap_pct": result_a.get("overlap", {}).get("overlap_pct", 0.0),
                "method_a_mean_gain": result_a.get("mean_gain", 0.0),
                "method_a_proportion_change": result_a.get("proportion_change_mean", 0.0),
                "method_b_overlap_pct": result_b.get("overlap", {}).get("overlap_pct", 0.0),
                "method_b_mean_gain": result_b.get("mean_gain", 0.0),
                "method_b_proportion_change": result_b.get("proportion_change_mean", 0.0),
                "method_a_detail": result_a,
                "method_b_detail": result_b,
            }
            records.append(record)

        except Exception as e:
            print(f"Error processing {audio_filename}: {e}")
            continue

        if (idx + 1) % 50 == 0 or (idx + 1) == total_samples:
            elapsed = time.time() - start_time
            avg = elapsed / (idx + 1)
            remaining = max(0.0, avg * total_samples - elapsed)

            a_overlaps = [r["method_a_overlap_pct"] for r in records]
            b_overlaps = [r["method_b_overlap_pct"] for r in records]
            mean_a = np.mean(a_overlaps) if a_overlaps else 0.0
            mean_b = np.mean(b_overlaps) if b_overlaps else 0.0

            print(f"  Progress: {idx + 1}/{total_samples} | "
                  f"A overlap: {mean_a:.1f}% | B overlap: {mean_b:.1f}% | "
                  f"Avg: {avg:.1f}s/sample | ETA: {remaining/60:.1f}m")

    total_time = time.time() - start_time

    # ========== Summary statistics ==========
    if not records:
        print("No records produced.")
        return

    a_overlaps = [r["method_a_overlap_pct"] for r in records]
    b_overlaps = [r["method_b_overlap_pct"] for r in records]
    a_gains = [r["method_a_mean_gain"] for r in records]
    b_gains = [r["method_b_mean_gain"] for r in records]

    print(f"\n{'='*60}")
    print(f"RESULTS  ({len(records)} samples, {total_time/60:.1f} min)")
    print(f"{'='*60}")
    print(f"  Method A (generic):     overlap {np.mean(a_overlaps):6.2f}% +/- {np.std(a_overlaps):5.2f}%  |  gain {np.mean(a_gains):.6f}")
    print(f"  Method B (label-aware): overlap {np.mean(b_overlaps):6.2f}% +/- {np.std(b_overlaps):5.2f}%  |  gain {np.mean(b_gains):.6f}")
    print(f"  Difference (B - A):     overlap {np.mean(b_overlaps) - np.mean(a_overlaps):+6.2f}%")

    b_wins = sum(1 for a, b in zip(a_overlaps, b_overlaps) if b > a)
    a_wins = sum(1 for a, b in zip(a_overlaps, b_overlaps) if a > b)
    ties = len(records) - b_wins - a_wins
    print(f"  B wins: {b_wins}  |  A wins: {a_wins}  |  Ties: {ties}")

    # Per-label breakdown
    label_stats: Dict[str, Dict] = {}
    for r in records:
        lbl = r["label"]
        if lbl not in label_stats:
            label_stats[lbl] = {"a_overlaps": [], "b_overlaps": []}
        label_stats[lbl]["a_overlaps"].append(r["method_a_overlap_pct"])
        label_stats[lbl]["b_overlaps"].append(r["method_b_overlap_pct"])

    print(f"\nPer-label breakdown:")
    print(f"  {'Label':<12} {'N':>4}  {'A overlap':>10}  {'B overlap':>10}  {'Diff':>8}")
    for lbl in sorted(label_stats.keys()):
        s = label_stats[lbl]
        n = len(s["a_overlaps"])
        ma = np.mean(s["a_overlaps"])
        mb = np.mean(s["b_overlaps"])
        print(f"  {lbl:<12} {n:>4}  {ma:>9.2f}%  {mb:>9.2f}%  {mb - ma:>+7.2f}%")
    print(f"{'='*60}")

    # ========== Save results ==========
    # Save detailed JSON
    output_payload = {
        "summary": {
            "total_samples": len(records),
            "vsv_lambda": vsv_lambda,
            "vsv_beta": vsv_beta,
            "method_a_vp_prompt": GENERIC_VP_PROMPT,
            "method_b_vp_prompt_template": "Focus on the sound of {label}.",
            "method_a_mean_overlap_pct": float(np.mean(a_overlaps)),
            "method_a_std_overlap_pct": float(np.std(a_overlaps)),
            "method_b_mean_overlap_pct": float(np.mean(b_overlaps)),
            "method_b_std_overlap_pct": float(np.std(b_overlaps)),
            "method_a_mean_gain": float(np.mean(a_gains)),
            "method_b_mean_gain": float(np.mean(b_gains)),
            "b_wins": b_wins,
            "a_wins": a_wins,
            "ties": ties,
        },
        "records": records,
    }

    try:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2)
        print(f"\nDetailed results saved to {args.output_json}")
    except Exception as e:
        print(f"\nError saving JSON results: {e}")

    # Save compact CSV
    try:
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["audio_filename", "label",
                             "method_a_overlap_pct", "method_a_mean_gain", "method_a_proportion_change",
                             "method_b_overlap_pct", "method_b_mean_gain", "method_b_proportion_change"])
            for r in records:
                writer.writerow([
                    r["audio_filename"], r["label"],
                    r["method_a_overlap_pct"], r["method_a_mean_gain"], r["method_a_proportion_change"],
                    r["method_b_overlap_pct"], r["method_b_mean_gain"], r["method_b_proportion_change"],
                ])
        print(f"CSV results saved to {args.output_csv}")
    except Exception as e:
        print(f"Error saving CSV results: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare generic vs label-aware VSV prompts on Animal sound dataset"
    )

    parser.add_argument("--metadata_path", type=str,
                        default="/work/andrew99245/audios/sdata/Animal/metadata.csv",
                        help="Path to Animal metadata CSV")
    parser.add_argument("--audio_dir", type=str,
                        default="/work/andrew99245/audios/sdata/Animal/audio",
                        help="Directory containing Animal audio files")
    parser.add_argument("--output_json", type=str,
                        default="animal_focus_comparison.json",
                        help="Output path for detailed JSON results")
    parser.add_argument("--output_csv", type=str,
                        default="animal_focus_comparison.csv",
                        help="Output path for compact CSV results")
    parser.add_argument("--vsv_lambda", type=float, default=0.05,
                        help="Vector steering strength (lambda). Default: 0.05")
    parser.add_argument("--vsv_beta", type=float, default=0.0,
                        help="Layer-specific steering multiplier (beta). Default: 0.0")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples to process")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose output")

    args = parser.parse_args()
    main(args)
