#!/usr/bin/env python3
"""
Compare how attention is distributed between the first and second half of audio tokens.

For each sample, we run two passes with the original model (no vector steering):
1) Baseline prompt (question + choices)
2) Modified prompt with the prefix: "Focus on the second half of the audio. "

For both prompts we capture attention weights (output_attentions=True) and measure,
per layer, how much attention is directed TO the first-half audio tokens vs the
second-half audio tokens. We then aggregate the proportions across the dataset and
report the differences between the two prompt setups.
"""

import os
import json
import argparse
from typing import Dict, List, Tuple

import librosa
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Constants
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
    """Convert multi-channel audio to mono."""
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def build_prompt(question: str, choices: List[str], prefix: str = "") -> str:
    """Construct the prompt with optional prefix and multiple-choice options."""
    question_text = f"{prefix}{question}".strip()
    option_letters = [chr(ord('A') + i) for i in range(len(choices))]
    option_lines = [f"{letter}. {choice}" for letter, choice in zip(option_letters, choices)]
    options_block = "\n".join(option_lines)
    answer_instruction = f"Answer with ONLY the option letter ({'/'.join(option_letters)})."
    return f"{question_text}\n\n{options_block}\n\n{answer_instruction}"


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    """Return boolean mask of audio token positions."""
    audio_mask = (input_ids == AUDIO_TOKEN_ID).cpu().numpy()
    return audio_mask


def run_forward_with_attention(
    audio_path: str,
    prompt: str,
    choices: List[str],
) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
    """Run a forward pass with output_attentions=True and return attentions + audio mask."""
    global model, processor

    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))

    messages = [
        {"role": "user", "content": [
            {"type": "audio", "audio_url": audio_path},
            {"type": "text", "text": prompt},
        ]},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)
    # Keep token ids as integer type; move others to model dtype.
    processed_inputs = {}
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            processed_inputs[k] = v
            continue
        if k == "input_ids":
            processed_inputs[k] = v.to(model.device)  # keep long dtype
        else:
            processed_inputs[k] = v.to(model.device).to(model.dtype)
    inputs = processed_inputs

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    attention_dict = {}
    if hasattr(output, "attentions") and output.attentions is not None:
        for layer_idx, attn in enumerate(output.attentions):
            attention_dict[f"layer_{layer_idx}"] = attn.detach().cpu()

    audio_mask = identify_audio_tokens(inputs["input_ids"])
    return attention_dict, audio_mask


def compute_half_attention(attention_dict: Dict[str, torch.Tensor], audio_mask: np.ndarray) -> Dict[str, Dict]:
    """
    Compute attention directed to first-half vs second-half audio tokens for each layer.

    Attention is aggregated over all query positions; we sum attention mass going TO
    first-half audio tokens and second-half audio tokens, then compute their proportions.
    """
    if not attention_dict:
        return {}

    batch_size = list(attention_dict.values())[0].shape[0]
    seq_len = list(attention_dict.values())[0].shape[-1]

    # Align mask length with sequence length (truncate/pad if needed).
    mask = audio_mask
    if mask.shape[1] > seq_len:
        mask = mask[:, :seq_len]
    elif mask.shape[1] < seq_len:
        pad = np.zeros((batch_size, seq_len - mask.shape[1]), dtype=bool)
        mask = np.concatenate([mask, pad], axis=1)

    audio_positions = np.where(mask[0])[0]  # assume batch size 1
    if len(audio_positions) == 0:
        return {}

    midpoint = len(audio_positions) // 2
    first_half_idx = audio_positions[:midpoint]
    second_half_idx = audio_positions[midpoint:]

    # Guard against empty halves
    if len(first_half_idx) == 0:
        first_half_idx = second_half_idx[:1] if len(second_half_idx) > 0 else np.array([], dtype=int)
    if len(second_half_idx) == 0:
        second_half_idx = first_half_idx[-1:] if len(first_half_idx) > 0 else np.array([], dtype=int)

    results = {}
    for layer_name, attn in attention_dict.items():
        # attn shape: (batch, heads, seq_len, seq_len)
        attn_avg = attn.mean(dim=0).mean(dim=0)  # (seq_len, seq_len)

        total_to_first = attn_avg[:, first_half_idx].sum().item() if len(first_half_idx) else 0.0
        total_to_second = attn_avg[:, second_half_idx].sum().item() if len(second_half_idx) else 0.0
        total_audio = total_to_first + total_to_second

        prop_first = total_to_first / total_audio if total_audio > 0 else 0.0
        prop_second = total_to_second / total_audio if total_audio > 0 else 0.0

        results[layer_name] = {
            "total_to_first": total_to_first,
            "total_to_second": total_to_second,
            "prop_first": prop_first,
            "prop_second": prop_second,
            "num_audio_tokens": len(audio_positions),
            "first_half_tokens": len(first_half_idx),
            "second_half_tokens": len(second_half_idx),
        }

    return results


def load_dataset(file_path: str) -> List[Dict]:
    """Load MMAU dataset JSON."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def process_sample(audio_path: str, question: str, choices: List[str], prompt_prefix: str) -> Dict[str, Dict]:
    """Run forward pass and compute half-attention metrics for a single sample."""
    prompt = build_prompt(question, choices, prefix=prompt_prefix)
    attention_dict, audio_mask = run_forward_with_attention(audio_path, prompt, choices)
    half_metrics = compute_half_attention(attention_dict, audio_mask)
    return half_metrics


def aggregate_metrics(per_sample: List[Dict[str, Dict]]) -> Dict[int, Dict[str, float]]:
    """
    Aggregate per-layer proportions across samples.

    Returns:
        {layer_idx: {"prop_first_mean": ..., "prop_second_mean": ..., "count": n}}
    """
    aggregate = {}
    for sample_metrics in per_sample:
        for layer_name, metrics in sample_metrics.items():
            layer_idx = int(layer_name.split("_")[1])
            if layer_idx not in aggregate:
                aggregate[layer_idx] = {"prop_first": [], "prop_second": []}
            aggregate[layer_idx]["prop_first"].append(metrics["prop_first"])
            aggregate[layer_idx]["prop_second"].append(metrics["prop_second"])

    results = {}
    for layer_idx, values in aggregate.items():
        results[layer_idx] = {
            "prop_first_mean": float(np.mean(values["prop_first"])) if values["prop_first"] else 0.0,
            "prop_second_mean": float(np.mean(values["prop_second"])) if values["prop_second"] else 0.0,
            "count": len(values["prop_first"]),
        }
    return results


def plot_comparison(baseline: Dict[int, Dict[str, float]], focused: Dict[int, Dict[str, float]], output_dir: str):
    """Visualize proportion to second-half audio across layers for both prompts."""
    os.makedirs(output_dir, exist_ok=True)

    layers = sorted(set(baseline.keys()) | set(focused.keys()))
    baseline_second = [baseline.get(l, {}).get("prop_second_mean", 0.0) for l in layers]
    focused_second = [focused.get(l, {}).get("prop_second_mean", 0.0) for l in layers]
    diff_second = [f - b for f, b in zip(focused_second, baseline_second)]

    # Line plot of proportions
    plt.figure(figsize=(12, 6))
    plt.plot(layers, baseline_second, "o-", label="Baseline prompt", linewidth=2)
    plt.plot(layers, focused_second, "s-", label="Focus second half prompt", linewidth=2)
    plt.xlabel("Layer Index")
    plt.ylabel("Proportion of attention TO second-half audio tokens")
    plt.title("Attention to Audio Second Half Across Layers")
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 1])
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "proportion_second_half.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Bar plot of differences
    plt.figure(figsize=(12, 6))
    plt.bar(layers, diff_second, color="#FF6B6B", alpha=0.8)
    plt.xlabel("Layer Index")
    plt.ylabel("Δ Proportion (focused - baseline)")
    plt.title("Change in Attention to Audio Second Half")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "delta_second_half.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main(args):
    initialize_model()

    dataset = load_dataset(args.dataset_file)
    if args.max_samples and args.max_samples < len(dataset):
        dataset = dataset[: args.max_samples]
    print(f"🔢 Processing {len(dataset)} samples")

    baseline_metrics = []
    focused_metrics = []

    for sample in tqdm(dataset, desc="Samples"):
        audio_filename = os.path.basename(sample["audio_id"])
        audio_path = os.path.join(args.audio_root_dir, audio_filename)
        if not os.path.exists(audio_path):
            print(f"⚠️  Missing audio: {audio_path}")
            continue

        question = sample["question"]
        choices = sample["choices"]

        # Baseline prompt
        base_metrics = process_sample(audio_path, question, choices, prompt_prefix="")
        # Focused prompt
        focused_prefix = "Focus on the second half of the audio. "
        focus_metrics = process_sample(audio_path, question, choices, prompt_prefix=focused_prefix)

        if base_metrics:
            baseline_metrics.append(base_metrics)
        if focus_metrics:
            focused_metrics.append(focus_metrics)

    # Aggregate
    baseline_agg = aggregate_metrics(baseline_metrics)
    focused_agg = aggregate_metrics(focused_metrics)

    # Compute per-layer deltas
    deltas = {}
    all_layers = sorted(set(baseline_agg.keys()) | set(focused_agg.keys()))
    for layer_idx in all_layers:
        b = baseline_agg.get(layer_idx, {})
        f = focused_agg.get(layer_idx, {})
        deltas[layer_idx] = {
            "delta_prop_second": f.get("prop_second_mean", 0.0) - b.get("prop_second_mean", 0.0),
            "baseline_prop_second": b.get("prop_second_mean", 0.0),
            "focused_prop_second": f.get("prop_second_mean", 0.0),
        }

    os.makedirs(args.output_dir, exist_ok=True)

    # Save aggregate results
    results = {
        "baseline": baseline_agg,
        "focused_second_half_prompt": focused_agg,
        "deltas": deltas,
    }
    with open(os.path.join(args.output_dir, "audio_halves_attention.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    plot_comparison(baseline_agg, focused_agg, args.output_dir)

    print(f"✅ Finished. Results saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare attention to audio halves with/without focus prompt.")
    parser.add_argument(
        "--dataset_file",
        type=str,
        default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
        help="Path to MMAU dataset JSON file",
    )
    parser.add_argument(
        "--audio_root_dir",
        type=str,
        default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
        help="Directory containing audio files",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="attention_audio_halves_results",
        help="Where to save outputs",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on number of samples to process",
    )

    args = parser.parse_args()
    main(args)
