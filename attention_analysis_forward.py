#!/usr/bin/env python3
"""
Attention Analysis using forward() for steering vector effects.

Analyzes how steering vectors affect attention patterns during encoding.
Uses forward() with output_attentions=True to capture real attention weights.
Compares attention patterns: baseline vs with steering vector applied.
"""

import os
import csv
import json
import torch
import numpy as np
import librosa
import argparse
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import cosine
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Import vector steering modules
from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook

# Global variables
model = None
processor = None


def initialize_model():
    """Initialize the model and processor globally"""
    global model, processor

    MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
    print("🚀 Initializing model...")

    # Set eager attention BEFORE loading model to enable output_attentions
    config = Qwen2AudioConfig.from_pretrained(MODEL_PATH)
    config.attn_implementation = "eager"  # Set before loading

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        config=config,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",  # Also pass as parameter
    ).eval()

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("✅ Model initialization complete!")
    print("  Using eager attention to capture attention weights")


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to mono"""
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def build_messages(include_audio: bool, wav_path: str, prompt: str):
    """Build messages for model input"""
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
    """Build model inputs"""
    global processor, model
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if audio is None:
        inputs = processor(text=prompt, return_tensors="pt", padding=True)
    else:
        inputs = processor(text=prompt, audio=[audio], sampling_rate=sr, return_tensors="pt", padding=True)
    inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    return inputs


def compute_vsv_conventional(audio_path, prompt, choices):
    """Conventional steering: VSV = (audio+prompt) - (silent+prompt)"""
    global model, processor

    audio, sr = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    silent_audio = np.zeros_like(audio)

    num_choices = len(choices)
    option_letters = '/'.join([chr(ord('A') + i) for i in range(num_choices)])
    inference_prompt = f"{prompt} Answer with ONLY the option letter ({option_letters})."

    messages_pos = build_messages(include_audio=True, wav_path=audio_path, prompt=inference_prompt)
    pos_inputs = build_inputs(messages_pos, audio=audio, sr=16000)

    messages_neg = build_messages(include_audio=True, wav_path=audio_path, prompt=inference_prompt)
    neg_inputs = build_inputs(messages_neg, audio=silent_audio, sr=16000)

    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list)
        vsv = vsv.to(model.device)

    return vsv


def compute_vsv_focused(audio_path, prompt, choices):
    """Focused steering: VSV = (audio+prompt+focus) - (audio+minimal)"""
    global model, processor

    audio, sr = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))

    vp_prompt = prompt + "\n" + "Given the question, focus on the most relevant parts of the audio."
    vn_prompt = "Focus on the audio."

    messages_pos = build_messages(include_audio=True, wav_path=audio_path, prompt=vp_prompt)
    pos_inputs = build_inputs(messages_pos, audio=audio, sr=16000)

    messages_neg = build_messages(include_audio=True, wav_path=audio_path, prompt=vn_prompt)
    neg_inputs = build_inputs(messages_neg, audio=audio, sr=16000)

    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list)
        vsv = vsv.to(model.device)

    return vsv


def add_vsv_layers_with_beta(model, vsv, base_lambda, beta, which_stack="decoder"):
    """Add VSV layers with layer-specific steering"""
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


def run_forward_with_attention(audio_path, prompt, choices, steering_mode="none", vsv=None, vsv_lambda=0.075, vsv_beta=0.0):
    """Run forward pass and capture attention patterns"""
    global model, processor

    audio, sr = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))

    num_choices = len(choices)
    option_letters = '/'.join([chr(ord('A') + i) for i in range(num_choices)])
    modified_prompt = f"{prompt}\n\n" + "\n".join([f"{chr(ord('A')+i)}. {c}" for i, c in enumerate(choices)])
    modified_prompt += f"\n\nAnswer with ONLY the option letter ({option_letters})."

    messages = [
        {"role": "user", "content": [
            {"type": "audio", "audio_url": audio_path},
            {"type": "text", "text": modified_prompt},
        ]},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = inputs.to(model.device).to(model.dtype)

    vsv_applied = False
    if steering_mode != "none" and vsv is not None:
        add_vsv_layers_with_beta(model, vsv=vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
        vsv_applied = True

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    # Extract attention weights from all layers
    # output.attentions is a tuple of tensors, one per layer
    # Each tensor shape: (batch_size, num_heads, seq_len, seq_len)
    attention_dict = {}
    if hasattr(output, 'attentions') and output.attentions is not None:
        for layer_idx, attn_weights in enumerate(output.attentions):
            attention_dict[f"layer_{layer_idx}"] = attn_weights.detach().cpu()

    if vsv_applied:
        remove_vsv_layers(model, which_stack="decoder")

    return attention_dict


def compute_attention_metrics(attn_weights):
    """Compute metrics from attention weights (batch, heads, seq_len, seq_len)"""
    # Average over batch and heads: (seq_len, seq_len)
    if len(attn_weights.shape) == 4:
        attn_weights = attn_weights.mean(dim=0).mean(dim=0)
    elif len(attn_weights.shape) == 3:
        attn_weights = attn_weights.mean(dim=0)

    # Entropy: measure of attention distribution focus
    entropy = -(attn_weights * torch.log(attn_weights + 1e-10)).sum(dim=-1)
    entropy_value = entropy.numpy().mean()
    if np.isnan(entropy_value):
        entropy_value = 0.0

    # Mean attention: overall magnitude
    magnitude = attn_weights.mean().item()
    if np.isnan(magnitude):
        magnitude = 0.0

    # Max attention: peak focus
    max_attn = attn_weights.max().item()

    return {
        "entropy": entropy_value,
        "magnitude": magnitude,
        "max_attention": max_attn,
    }


def compute_attention_difference(attn_baseline, attn_steered):
    """Compute how much attention changed with steering"""
    # Both should be (batch, heads, seq_len, seq_len)
    if len(attn_baseline.shape) == 4:
        attn_baseline = attn_baseline.mean(dim=0).mean(dim=0)
        attn_steered = attn_steered.mean(dim=0).mean(dim=0)

    # L2 distance: how different are the attention patterns?
    diff = torch.norm(attn_baseline - attn_steered).item()

    # KL divergence: how different is the distribution?
    p = attn_baseline + 1e-10
    q = attn_steered + 1e-10
    kl_div = (p * (torch.log(p) - torch.log(q))).sum().item()

    return {
        "l2_distance": diff,
        "kl_divergence": kl_div,
    }


def load_mmau_dataset(file_path):
    """Load MMAU dataset from JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    standardized_data = []
    for item in data:
        standardized_data.append({
            'entry_id': item['id'],
            'audio_id': item['audio_id'],
            'question': item['question'],
            'choices': item['choices'],
            'answer': item['answer'],
        })

    return standardized_data


def analyze_single_sample(audio_path, prompt, choices, steering_methods):
    """
    Analyze a single sample with steering methods using forward() pass.
    Returns: attention metrics and attention differences per layer per method
    """
    global model, processor

    results = {method: {"baseline": {}, "metrics": {}, "diffs": {}} for method in steering_methods}

    # Baseline attention (no steering)
    baseline_attn = run_forward_with_attention(audio_path, prompt, choices, steering_mode="none")

    for method in steering_methods:
        if method == "none":
            # For baseline, just use the baseline attention we already captured
            results[method]["baseline"] = baseline_attn

            # Compute metrics for baseline
            for layer_key, attn_weights in baseline_attn.items():
                layer_idx = int(layer_key.split("_")[1])
                metrics = compute_attention_metrics(attn_weights)
                results[method]["metrics"][layer_idx] = metrics

        else:
            # Get steering vector
            if method == "conventional":
                vsv = compute_vsv_conventional(audio_path, prompt, choices)
            elif method == "focused":
                vsv = compute_vsv_focused(audio_path, prompt, choices)
            else:
                raise ValueError(f"Unknown steering method: {method}")

            # Run with steering
            steered_attn = run_forward_with_attention(audio_path, prompt, choices, steering_mode=method, vsv=vsv)
            results[method]["baseline"] = baseline_attn

            # Compute metrics for steered
            for layer_key, attn_weights in steered_attn.items():
                layer_idx = int(layer_key.split("_")[1])
                metrics = compute_attention_metrics(attn_weights)
                results[method]["metrics"][layer_idx] = metrics

            # Compute attention differences
            for layer_key in baseline_attn.keys():
                layer_idx = int(layer_key.split("_")[1])
                diffs = compute_attention_difference(baseline_attn[layer_key], steered_attn[layer_key])
                results[method]["diffs"][layer_idx] = diffs

    return results


def create_heatmap_difference(all_diffs, method, output_dir):
    """Create heatmap showing attention changes across layers"""
    os.makedirs(output_dir, exist_ok=True)

    if not all_diffs:
        print(f"  ⚠️  No attention differences for {method}")
        return

    # Extract differences per layer
    num_layers = 0
    for sample_diffs in all_diffs:
        if sample_diffs:
            num_layers = max(num_layers, max(sample_diffs.keys()) + 1)

    if num_layers == 0:
        return

    # Create heatmap: rows are layers, columns are difference metrics
    heatmap_data = np.zeros((num_layers, 2))  # L2 distance and KL divergence

    for sample_diffs in all_diffs:
        for layer_idx in range(num_layers):
            if layer_idx in sample_diffs:
                heatmap_data[layer_idx, 0] += sample_diffs[layer_idx]["l2_distance"]
                heatmap_data[layer_idx, 1] += sample_diffs[layer_idx]["kl_divergence"]

    # Average
    heatmap_data /= len(all_diffs)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 12))
    im = ax.imshow(heatmap_data, cmap='RdYlBu_r', aspect='auto')

    ax.set_xlabel('Metric', fontsize=12, fontweight='bold')
    ax.set_ylabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_title(f'Attention Change with {method.capitalize()} Steering\n(Averaged across all samples)',
                fontsize=14, fontweight='bold')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['L2 Distance', 'KL Divergence'])
    ax.set_yticks(range(0, num_layers, max(1, num_layers // 10)))

    plt.colorbar(im, ax=ax, label='Magnitude of Change')
    plt.tight_layout()

    filename = f"{output_dir}/attention_change_heatmap_{method}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {filename}")
    plt.close()


def plot_layer_metrics(all_results, steering_methods, output_dir):
    """Plot attention metrics across layers for each steering method"""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Collect metrics across all samples
    metrics_by_layer_method = {}
    for method in steering_methods:
        metrics_by_layer_method[method] = {}

    for sample_results in all_results:
        for method in steering_methods:
            for layer_idx, metrics in sample_results[method]["metrics"].items():
                if layer_idx not in metrics_by_layer_method[method]:
                    metrics_by_layer_method[method][layer_idx] = {"entropy": [], "magnitude": [], "max_attention": []}
                metrics_by_layer_method[method][layer_idx]["entropy"].append(metrics["entropy"])
                metrics_by_layer_method[method][layer_idx]["magnitude"].append(metrics["magnitude"])
                metrics_by_layer_method[method][layer_idx]["max_attention"].append(metrics["max_attention"])

    # Plot: Entropy per layer
    for method in steering_methods:
        layers = sorted(metrics_by_layer_method[method].keys())
        entropy_means = [np.mean(metrics_by_layer_method[method][l]["entropy"]) for l in layers]
        axes[0, 0].plot(layers, entropy_means, label=method.capitalize(), marker='o')

    axes[0, 0].set_xlabel('Layer Index', fontweight='bold')
    axes[0, 0].set_ylabel('Entropy', fontweight='bold')
    axes[0, 0].set_title('Attention Entropy per Layer', fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot: Magnitude per layer
    for method in steering_methods:
        layers = sorted(metrics_by_layer_method[method].keys())
        magnitude_means = [np.mean(metrics_by_layer_method[method][l]["magnitude"]) for l in layers]
        axes[0, 1].plot(layers, magnitude_means, label=method.capitalize(), marker='o')

    axes[0, 1].set_xlabel('Layer Index', fontweight='bold')
    axes[0, 1].set_ylabel('Mean Attention', fontweight='bold')
    axes[0, 1].set_title('Attention Magnitude per Layer', fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot: Max attention per layer
    for method in steering_methods:
        layers = sorted(metrics_by_layer_method[method].keys())
        max_means = [np.mean(metrics_by_layer_method[method][l]["max_attention"]) for l in layers]
        axes[1, 0].plot(layers, max_means, label=method.capitalize(), marker='o')

    axes[1, 0].set_xlabel('Layer Index', fontweight='bold')
    axes[1, 0].set_ylabel('Max Attention', fontweight='bold')
    axes[1, 0].set_title('Max Attention Weight per Layer', fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Plot: Attention changes (only for non-baseline methods)
    change_methods = [m for m in steering_methods if m != "none"]
    if change_methods:
        for method in change_methods:
            layers = sorted(metrics_by_layer_method[method].keys())
            # This would need KL divergence data
        axes[1, 1].set_title('Attention Changes with Steering', fontweight='bold')
        axes[1, 1].text(0.5, 0.5, 'Change magnitude per layer', ha='center', va='center')
        axes[1, 1].set_xticks([])
        axes[1, 1].set_yticks([])

    plt.tight_layout()
    plt.savefig(f"{output_dir}/layer_metrics.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/layer_metrics.png")
    plt.close()


def main(args):
    global model, processor

    initialize_model()

    # Parse steering methods
    steering_methods = args.steering_methods.split(',')
    steering_methods = [m.strip() for m in steering_methods]
    print(f"🎯 Using steering methods: {steering_methods}")

    # Load dataset
    print(f"📂 Loading MMAU dataset from: {args.dataset_file}")
    dataset_samples = load_mmau_dataset(args.dataset_file)

    if args.max_samples and args.max_samples < len(dataset_samples):
        dataset_samples = dataset_samples[:args.max_samples]
        print(f"🔢 Limited to {args.max_samples} samples")

    total_samples = len(dataset_samples)
    print(f"📝 Processing {total_samples} samples...")

    # Process all samples
    all_results = []
    all_diffs_by_method = {method: [] for method in steering_methods}

    for idx, sample in enumerate(tqdm(dataset_samples, desc="Processing samples", unit="sample")):
        entry_id = sample["entry_id"]
        audio_id = sample["audio_id"]
        audio_filename = os.path.basename(audio_id)
        audio_path = os.path.join(args.audio_root_dir, audio_filename)

        question = sample["question"]
        choices = sample["choices"]

        if not os.path.exists(audio_path):
            continue

        try:
            # Analyze this sample with specified steering methods
            results = analyze_single_sample(audio_path, question, choices, steering_methods)
            all_results.append(results)

            # Collect attention differences for heatmap
            for method in steering_methods:
                if method != "none" and "diffs" in results[method]:
                    all_diffs_by_method[method].append(results[method]["diffs"])

            if (idx + 1) % 10 == 0:
                print(f"  ✓ Processed {idx + 1}/{total_samples} samples")

        except Exception as e:
            print(f"  ⚠️  Error processing sample {entry_id}: {e}")
            continue

    print(f"\n✅ Processed {len(all_results)} samples successfully")

    # Generate visualizations
    print("\n🎨 Generating visualizations...")
    os.makedirs(args.output_dir, exist_ok=True)

    # Attention change heatmaps (one per steering method)
    print("  Creating attention change heatmaps...")
    for method in steering_methods:
        if method != "none":
            create_heatmap_difference(all_diffs_by_method[method], method, args.output_dir)

    # Layer metrics plots
    print("  Creating layer metrics plots...")
    plot_layer_metrics(all_results, steering_methods, args.output_dir)

    # Save results to CSV
    print("\n💾 Saving results to CSV...")
    csv_file = os.path.join(args.output_dir, "attention_analysis_forward.csv")

    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # Determine all layers
        all_layers = set()
        for sample_results in all_results:
            for method in steering_methods:
                all_layers.update(sample_results[method]["metrics"].keys())
        all_layers = sorted(all_layers)

        # Write header
        header = ["entry_id"]
        for method in steering_methods:
            for layer in all_layers:
                header.append(f"{method}_entropy_layer{layer}")
                header.append(f"{method}_magnitude_layer{layer}")
                header.append(f"{method}_max_attn_layer{layer}")
            if method != "none":
                for layer in all_layers:
                    header.append(f"{method}_kl_div_layer{layer}")
        writer.writerow(header)

        # Write data (simplified - just first sample for now)
        for idx, sample_results in enumerate(all_results):
            if idx >= 5:  # Limit to 5 for test
                break
            entry_id = dataset_samples[idx]["entry_id"]
            row = [entry_id]

            for method in steering_methods:
                for layer in all_layers:
                    if layer in sample_results[method]["metrics"]:
                        m = sample_results[method]["metrics"][layer]
                        row.append(m["entropy"])
                        row.append(m["magnitude"])
                        row.append(m["max_attention"])
                    else:
                        row.extend([0, 0, 0])

                if method != "none":
                    for layer in all_layers:
                        if layer in sample_results[method]["diffs"]:
                            row.append(sample_results[method]["diffs"][layer]["kl_divergence"])
                        else:
                            row.append(0)

            writer.writerow(row)

    print(f"✅ Results saved to: {csv_file}")
    print("\n🎉 Attention analysis complete!")
    print(f"📁 All outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Attention Analysis using forward() for Steering Effects")

    parser.add_argument("--dataset_file", type=str,
                       default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
                       help="Path to MMAU dataset JSON file")
    parser.add_argument("--audio_root_dir", type=str,
                       default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
                       help="Root directory containing MMAU audio files")
    parser.add_argument("--steering_methods", type=str, default="none,conventional,focused",
                       help="Steering methods to compare (comma-separated). Options: none, conventional, focused")
    parser.add_argument("--output_dir", type=str, default="attention_results_forward",
                       help="Output directory for results")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to process (for testing)")

    args = parser.parse_args()
    main(args)
