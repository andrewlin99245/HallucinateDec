#!/usr/bin/env python3
"""
Compare attention to first vs second half of audio tokens, with and without vector steering.

Two runs per sample:
1) Baseline prompt (question + choices, no steering)
2) Steered run using a VSV computed from the SAME audio:
   - Vp prompt: "Focus on the second half of the audio."
   - Vn prompt: "Focus on the whole audio."

Both runs capture attentions (output_attentions=True) and measure, per layer, the raw
attention directed TO first-half vs second-half audio tokens. Results are aggregated
across the dataset and saved to JSON plus comparison plots.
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

# Vector steering utilities
from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook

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
    question_text = f"{prefix}Focus on the audio. {question}".strip()
    option_letters = [chr(ord("A") + i) for i in range(len(choices))]
    option_lines = [f"{letter}. {choice}" for letter, choice in zip(option_letters, choices)]
    options_block = "\n".join(option_lines)
    answer_instruction = f"Answer with ONLY the option letter ({'/'.join(option_letters)})."
    return f"{question_text}\n\n{options_block}\n\n{answer_instruction}"


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    """Return boolean mask of audio token positions."""
    audio_mask = (input_ids == AUDIO_TOKEN_ID).cpu().numpy()
    return audio_mask


def add_vsv_layers_with_beta(vsv: torch.Tensor, base_lambda: float, beta: float, which_stack: str = "decoder"):
    """Apply VSV across layers with beta scaling (matches existing steering utilities)."""
    global model
    layers = get_layers(model, which_stack=which_stack)
    layers, vsv_sliced = _slice_layers_and_vsv(layers, vsv, tar_layers=None)

    handles = []
    for i, blk in enumerate(layers):
        if 14 <= i <= 29:
            multiplier = 1 + beta
        else:
            multiplier = 1 - beta

        layer_lambda = base_lambda * multiplier
        h = blk.register_forward_hook(_make_vsv_hook(vsv_sliced[i], layer_lambda, layer_idx=i))
        handles.append(h)

    if not hasattr(model, "_vsv_handles"):
        model._vsv_handles = []
    model._vsv_handles.extend(handles)


def build_messages(audio_path: str, prompt: str):
    """Create chat-style messages with audio + prompt."""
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
    """Tokenize messages (with audio) and move tensors to model device/dtype."""
    global model, processor
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)

    processed_inputs = {}
    for k, v in inputs.items():
        if not torch.is_tensor(v):
            processed_inputs[k] = v
            continue
        if k == "input_ids":
            processed_inputs[k] = v.to(model.device)
        else:
            processed_inputs[k] = v.to(model.device).to(model.dtype)
    return processed_inputs


def compute_vsv_second_half(audio_path: str) -> torch.Tensor:
    """Compute VSV using same audio only, with simple focus prompts (no question/choices)."""
    global model, processor

    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))

    duration_sec = len(audio) / 16000.0 if len(audio) > 0 else 0.0
    half_point = max(duration_sec / 2.0, 0.0)

    # Explicitly describe the time interval without naming halves
    vp_prompt = f"Focus on the first half of the audio."
    vn_prompt = "Focus on the whole audio."

    pos_inputs = build_inputs(build_messages(audio_path, vp_prompt), audio=audio)
    neg_inputs = build_inputs(build_messages(audio_path, vn_prompt), audio=audio)

    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list)
        vsv = vsv.to(model.device)
    return vsv


def run_forward_with_attention(
    audio_path: str,
    prompt: str,
    choices: List[str],
    apply_vsv: bool = False,
    vsv: torch.Tensor = None,
    vsv_lambda: float = 0.075,
    vsv_beta: float = 0.0,
) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
    """Run a forward pass (optionally steered) and return attentions + audio mask."""
    global model, processor

    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))

    messages = build_messages(audio_path, prompt)
    inputs = build_inputs(messages, audio=audio)

    vsv_applied = False
    if apply_vsv and vsv is not None:
        add_vsv_layers_with_beta(vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
        vsv_applied = True

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    if vsv_applied:
        remove_vsv_layers(model, which_stack="decoder")

    attention_dict = {}
    if hasattr(output, "attentions") and output.attentions is not None:
        for layer_idx, attn in enumerate(output.attentions):
            attention_dict[f"layer_{layer_idx}"] = attn.detach().cpu()

    audio_mask = identify_audio_tokens(inputs["input_ids"])
    return attention_dict, audio_mask


def compute_half_attention(attention_dict: Dict[str, torch.Tensor], audio_mask: np.ndarray) -> Dict[str, Dict]:
    """
    Compute raw attention directed to first-half vs second-half audio tokens for each layer.
    """
    if not attention_dict:
        return {}

    batch_size = list(attention_dict.values())[0].shape[0]
    seq_len = list(attention_dict.values())[0].shape[-1]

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

    if len(first_half_idx) == 0 and len(second_half_idx) > 0:
        first_half_idx = second_half_idx[:1]
    if len(second_half_idx) == 0 and len(first_half_idx) > 0:
        second_half_idx = first_half_idx[-1:]

    results = {}
    for layer_name, attn in attention_dict.items():
        attn_avg = attn.mean(dim=0).mean(dim=0)  # (seq_len, seq_len)

        total_to_first = attn_avg[:, first_half_idx].sum().item() if len(first_half_idx) else 0.0
        total_to_second = attn_avg[:, second_half_idx].sum().item() if len(second_half_idx) else 0.0
        total_audio = total_to_first + total_to_second

        results[layer_name] = {
            "total_to_first": total_to_first,
            "total_to_second": total_to_second,
            "total_audio": total_audio,
            "num_audio_tokens": len(audio_positions),
            "first_half_tokens": len(first_half_idx),
            "second_half_tokens": len(second_half_idx),
        }

    return results


def load_dataset(file_path: str) -> List[Dict]:
    """Load dataset JSON."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_metrics(per_sample: List[Dict[str, Dict]]) -> Dict[int, Dict[str, float]]:
    """Aggregate per-layer raw totals across samples."""
    aggregate = {}
    for sample_metrics in per_sample:
        for layer_name, metrics in sample_metrics.items():
            layer_idx = int(layer_name.split("_")[1])
            if layer_idx not in aggregate:
                aggregate[layer_idx] = {"total_first": [], "total_second": []}
            aggregate[layer_idx]["total_first"].append(metrics["total_to_first"])
            aggregate[layer_idx]["total_second"].append(metrics["total_to_second"])

    results = {}
    for layer_idx, values in aggregate.items():
        results[layer_idx] = {
            "total_first_mean": float(np.mean(values["total_first"])) if values["total_first"] else 0.0,
            "total_second_mean": float(np.mean(values["total_second"])) if values["total_second"] else 0.0,
            "count": len(values["total_first"]),
        }
    return results


def plot_comparison(baseline: Dict[int, Dict[str, float]], steered: Dict[int, Dict[str, float]], output_dir: str):
    """Visualize raw attention to the second half with and without steering."""
    os.makedirs(output_dir, exist_ok=True)

    layers = sorted(set(baseline.keys()) | set(steered.keys()))
    base_second = [baseline.get(l, {}).get("total_second_mean", 0.0) for l in layers]
    steer_second = [steered.get(l, {}).get("total_second_mean", 0.0) for l in layers]
    delta_second = [s - b for s, b in zip(steer_second, base_second)]

    plt.figure(figsize=(12, 6))
    plt.plot(layers, base_second, "o-", label="Baseline (no VSV)", linewidth=2)
    plt.plot(layers, steer_second, "s-", label="VSV: focus second half vs whole", linewidth=2)
    plt.xlabel("Layer Index")
    plt.ylabel("Mean raw attention TO second-half audio tokens")
    plt.title("Raw Attention to Audio Second Half Across Layers")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "raw_attention_second_half_vsv.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.bar(layers, delta_second, color="#FF6B6B", alpha=0.8)
    plt.xlabel("Layer Index")
    plt.ylabel("Δ Raw Attention (VSV - Baseline)")
    plt.title("Change in Raw Attention to Audio Second Half (VSV vs Baseline)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "delta_raw_second_half_vsv.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main(args):
    initialize_model()

    dataset = load_dataset(args.dataset_file)
    if args.max_samples and args.max_samples < len(dataset):
        dataset = dataset[: args.max_samples]
    print(f"🔢 Processing {len(dataset)} samples")

    baseline_metrics = []
    steered_metrics = []

    for sample in tqdm(dataset, desc="Samples"):
        audio_filename = os.path.basename(sample["audio_id"])
        audio_path = os.path.join(args.audio_root_dir, audio_filename)
        if not os.path.exists(audio_path):
            print(f"⚠️  Missing audio: {audio_path}")
            continue

        question = sample["question"]
        choices = sample["choices"]

        # Baseline
        base_prompt = build_prompt(question, choices, prefix="")
        base_attn, base_mask = run_forward_with_attention(audio_path, base_prompt, choices, apply_vsv=False)
        base_metrics = compute_half_attention(base_attn, base_mask)

        # Steered: VSV with second-half focus vs whole-audio focus
        try:
            vsv = compute_vsv_second_half(audio_path)
        except Exception as e:
            print(f"⚠️  VSV computation failed for {audio_path}: {e}")
            continue

        steer_prompt = base_prompt  # generation prompt stays the same; steering is applied via VSV
        steer_attn, steer_mask = run_forward_with_attention(
            audio_path,
            steer_prompt,
            choices,
            apply_vsv=True,
            vsv=vsv,
            vsv_lambda=args.vsv_lambda,
            vsv_beta=args.vsv_beta,
        )
        steer_metrics = compute_half_attention(steer_attn, steer_mask)

        if base_metrics:
            baseline_metrics.append(base_metrics)
        if steer_metrics:
            steered_metrics.append(steer_metrics)

    baseline_agg = aggregate_metrics(baseline_metrics)
    steered_agg = aggregate_metrics(steered_metrics)

    deltas = {}
    all_layers = sorted(set(baseline_agg.keys()) | set(steered_agg.keys()))
    for layer_idx in all_layers:
        b = baseline_agg.get(layer_idx, {})
        s = steered_agg.get(layer_idx, {})
        deltas[layer_idx] = {
            "delta_total_second": s.get("total_second_mean", 0.0) - b.get("total_second_mean", 0.0),
            "baseline_total_second": b.get("total_second_mean", 0.0),
            "steered_total_second": s.get("total_second_mean", 0.0),
        }

    os.makedirs(args.output_dir, exist_ok=True)
    results = {
        "baseline": baseline_agg,
        "steered_vsv_second_half": steered_agg,
        "deltas": deltas,
        "vsv_params": {"vsv_lambda": args.vsv_lambda, "vsv_beta": args.vsv_beta},
    }
    with open(os.path.join(args.output_dir, "audio_halves_attention_vsv.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    plot_comparison(baseline_agg, steered_agg, args.output_dir)
    print(f"✅ Finished. Results saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare attention to audio halves with VSV steering.")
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
        default="attention_audio_halves_vsv_results",
        help="Where to save outputs",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on number of samples to process",
    )
    parser.add_argument(
        "--vsv_lambda",
        type=float,
        default=0.075,
        help="Base lambda for VSV application",
    )
    parser.add_argument(
        "--vsv_beta",
        type=float,
        default=0.0,
        help="Layer scaling factor for VSV (beta)",
    )

    args = parser.parse_args()
    main(args)
