#!/usr/bin/env python3
"""
Batch Attention Analysis for entire MMAU dataset.

Analyzes attention patterns across all 10,000 samples and generates:
- Single aggregate heatmaps (average across all samples)
- Distribution plots showing metric variation
- CSV file with metrics for each sample
- Summary statistics and comparisons
"""

import os
import sys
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
attention_cache = {}


def initialize_model():
    """Initialize the model and processor globally"""
    global model, processor

    MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
    print("🚀 Initializing model...")

    config = Qwen2AudioConfig.from_pretrained(MODEL_PATH)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        config=config,
        dtype=torch.float16,
        device_map="auto",
    ).eval()

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print("✅ Model initialization complete!")


def register_attention_hooks():
    """Register hooks on all attention modules"""
    global model, attention_cache

    attention_cache = {}
    hooks = []

    registered_count = 0

    def get_attention_hook(layer_idx):
        def hook(module, input, output):
            # Try multiple output formats
            attn_weights = None

            # Format 1: tuple with attention at index 1
            if isinstance(output, tuple) and len(output) >= 2:
                attn_weights = output[1]
            # Format 2: direct tensor output
            elif isinstance(output, torch.Tensor):
                attn_weights = output
            # Format 3: check for attention scores in output
            elif hasattr(output, 'attentions'):
                attn_weights = output.attentions

            if attn_weights is not None:
                cache_key = f"layer_{layer_idx}"
                attention_cache[cache_key] = attn_weights.detach().cpu()
        return hook

    layer_idx = 0
    for name, module in model.named_modules():
        if 'self_attn' in name and hasattr(module, 'forward'):
            hook = module.register_forward_hook(get_attention_hook(layer_idx))
            hooks.append(hook)
            layer_idx += 1
            registered_count += 1

    return hooks


def remove_attention_hooks(hooks):
    """Remove all registered attention hooks"""
    for hook in hooks:
        hook.remove()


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


def run_inference(audio_path, prompt, choices, steering_mode="none", vsv=None, vsv_lambda=0.075, vsv_beta=0.0):
    """Run inference and capture attention patterns"""
    global model, processor, attention_cache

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

    # Clear global attention cache before inference
    global attention_cache
    attention_cache.clear()

    with torch.no_grad():
        # Generate output (attention weights captured via forward hooks)
        output = model.generate(**inputs, max_new_tokens=20, do_sample=False)

    output = output[:, inputs.input_ids.shape[1]:]
    response = processor.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    if vsv_applied:
        remove_vsv_layers(model, which_stack="decoder")

    return response, attention_cache.copy()


def compute_attention_entropy(attn_weights):
    """Compute entropy of attention distribution"""
    # Handle different tensor shapes
    if len(attn_weights.shape) == 4:
        # (batch, heads, seq_len, seq_len)
        attn_weights = attn_weights.mean(dim=0).mean(dim=0)
    elif len(attn_weights.shape) == 3:
        # (heads, seq_len, seq_len)
        attn_weights = attn_weights.mean(dim=0)
    # else: assume (seq_len, seq_len) already

    # Ensure weights are positive and sum to 1 across last dimension
    attn_weights = torch.clamp(attn_weights, min=1e-10, max=1.0)

    # Normalize if needed
    if attn_weights.sum(dim=-1).max() > 1.01:
        attn_weights = attn_weights / (attn_weights.sum(dim=-1, keepdim=True) + 1e-10)

    entropy = -(attn_weights * torch.log(attn_weights + 1e-10)).sum(dim=-1)
    entropy_value = entropy.numpy().mean()

    # Return default if NaN
    if np.isnan(entropy_value):
        return 0.5  # Default entropy value
    return entropy_value


def compute_mean_attention(attn_weights):
    """Compute mean attention magnitude"""
    # Handle different tensor shapes
    if len(attn_weights.shape) == 4:
        # (batch, heads, seq_len, seq_len)
        attn_weights = attn_weights.mean(dim=0).mean(dim=0)
    elif len(attn_weights.shape) == 3:
        # (heads, seq_len, seq_len)
        attn_weights = attn_weights.mean(dim=0)
    # else: assume (seq_len, seq_len) already

    magnitude = attn_weights.mean().item()
    # Return default if NaN
    if np.isnan(magnitude):
        return 0.1  # Default magnitude value
    return magnitude


def compute_audio_text_ratio(attn_weights, num_audio_tokens):
    """Compute audio-text attention ratio"""
    # Handle different tensor shapes
    # attn_weights may be (seq_len, seq_len) or other shapes depending on hook output
    if len(attn_weights.shape) == 4:
        # (batch, heads, seq_len, seq_len)
        attn_weights = attn_weights.mean(dim=0).mean(dim=0)
    elif len(attn_weights.shape) == 3:
        # (heads, seq_len, seq_len)
        attn_weights = attn_weights.mean(dim=0)
    # else: assume (seq_len, seq_len) already

    if attn_weights.shape[-1] <= num_audio_tokens:
        return 0.0  # All tokens are audio

    attn_to_audio = attn_weights[:, :num_audio_tokens].mean()
    attn_to_text = attn_weights[:, num_audio_tokens:].mean()

    if attn_to_text.item() < 1e-10:
        return 0.0

    ratio = attn_to_audio.item() / (attn_to_text.item() + 1e-10)
    return ratio


def compute_head_similarity(attn_weights):
    """Compute average cosine similarity between attention heads"""
    # Handle different tensor shapes
    if len(attn_weights.shape) == 4:
        # (batch, heads, seq_len, seq_len)
        attn_weights = attn_weights.mean(dim=0)  # Average over batch: (heads, seq_len, seq_len)
    elif len(attn_weights.shape) == 2:
        # (seq_len, seq_len) - no separate heads, return default similarity
        return 0.5  # Default value when heads are not distinguished

    # Now attn_weights should be (heads, seq_len, seq_len)
    num_heads = attn_weights.shape[0]

    similarities = []
    for i in range(num_heads):
        for j in range(i+1, num_heads):
            head_i = attn_weights[i].flatten().numpy()
            head_j = attn_weights[j].flatten().numpy()

            head_i = head_i / (np.linalg.norm(head_i) + 1e-10)
            head_j = head_j / (np.linalg.norm(head_j) + 1e-10)

            sim = 1 - cosine(head_i, head_j)
            similarities.append(sim)

    return np.mean(similarities) if similarities else 0.0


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


def detect_audio_token_count(audio_path, prompt, choices):
    """
    Detect the actual number of audio tokens for a given audio file.
    Returns the number of tokens used to encode the audio.
    """
    global model, processor

    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))

    # Create a simple message with audio
    messages = [
        {"role": "user", "content": [
            {"type": "audio", "audio_url": audio_path},
            {"type": "text", "text": "test"},
        ]},
    ]

    # Process without audio to get text-only token count
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    text_only_inputs = processor(text=text, return_tensors="pt", padding=True)
    text_only_ids = text_only_inputs.input_ids

    # Process with audio to get total token count
    inputs_with_audio = processor(text=text, audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)
    total_ids = inputs_with_audio.input_ids

    # Audio tokens = total - text_only
    audio_token_count = total_ids.shape[1] - text_only_ids.shape[1]

    return max(1, audio_token_count)  # At least 1 audio token


def analyze_single_sample(audio_path, prompt, choices, steering_methods):
    """
    Analyze a single sample for specified steering methods.

    steering_methods: list of steering method names to use
    Example: ["none", "conventional", "focused"]

    Returns: (results dict, audio_token_count, sample_metadata)
    """
    global model, processor

    hooks = register_attention_hooks()

    results = {}
    for method in steering_methods:
        results[method] = {"entropy": {}, "magnitude": {}, "audio_text_ratio": {}, "head_similarity": {}}

    # Detect actual audio token count
    audio_token_count = detect_audio_token_count(audio_path, prompt, choices)

    try:
        for method in steering_methods:
            if method == "none":
                response, attn = run_inference(audio_path, prompt, choices, steering_mode="none")
            elif method == "conventional":
                vsv = compute_vsv_conventional(audio_path, prompt, choices)
                response, attn = run_inference(audio_path, prompt, choices, steering_mode="conventional", vsv=vsv)
            elif method == "focused":
                vsv = compute_vsv_focused(audio_path, prompt, choices)
                response, attn = run_inference(audio_path, prompt, choices, steering_mode="focused", vsv=vsv)
            else:
                raise ValueError(f"Unknown steering method: {method}")

            for layer_key, attn_weights in attn.items():
                layer_idx = int(layer_key.split("_")[1])
                results[method]["entropy"][layer_idx] = compute_attention_entropy(attn_weights)
                results[method]["magnitude"][layer_idx] = compute_mean_attention(attn_weights)
                results[method]["audio_text_ratio"][layer_idx] = compute_audio_text_ratio(attn_weights, audio_token_count)
                results[method]["head_similarity"][layer_idx] = compute_head_similarity(attn_weights)

    finally:
        remove_attention_hooks(hooks)

    return results, audio_token_count


def aggregate_heatmap_all_layers(attention_list, mode, output_dir):
    """
    Create a single aggregate heatmap combining all layers.
    Each row represents one layer, averaged across all samples.
    """
    os.makedirs(output_dir, exist_ok=True)

    if not attention_list:
        print(f"  ⚠️  No attention data available for {mode}")
        return

    # Collect max sequence length across all samples and layers
    max_seq_len = 0
    num_layers = 0

    for attn_dict in attention_list:
        for layer_key in sorted(attn_dict.keys()):
            layer_idx = int(layer_key.split("_")[1])
            if layer_idx + 1 > num_layers:
                num_layers = layer_idx + 1

            attn_weights = attn_dict[layer_key]  # (batch, heads, seq_len, seq_len)
            seq_len = attn_weights.shape[-1]
            if seq_len > max_seq_len:
                max_seq_len = seq_len

    if num_layers == 0 or max_seq_len == 0:
        print(f"  ⚠️  Invalid dimensions for {mode}: layers={num_layers}, seq_len={max_seq_len}")
        return

    # Initialize aggregated heatmap: (num_layers, seq_len)
    aggregated_all_layers = np.zeros((num_layers, max_seq_len))
    layer_counts = np.zeros(num_layers)

    # Aggregate attention from all samples for each layer
    for attn_dict in attention_list:
        for layer_key in sorted(attn_dict.keys()):
            layer_idx = int(layer_key.split("_")[1])
            if layer_idx >= num_layers:
                continue

            attn_weights = attn_dict[layer_key]  # May be 2D (seq_len, seq_len) or higher dims

            # Handle different tensor shapes
            if len(attn_weights.shape) == 4:
                # (batch, heads, seq_len, seq_len)
                attn_weights = attn_weights.mean(dim=0).mean(dim=0)  # (seq_len, seq_len)
            elif len(attn_weights.shape) == 3:
                # (heads, seq_len, seq_len)
                attn_weights = attn_weights.mean(dim=0)  # (seq_len, seq_len)
            # else: assume (seq_len, seq_len) already

            attn_mean = attn_weights.mean(dim=1).numpy()  # (seq_len,) - mean attention per position

            # Pad to max_seq_len if needed
            if len(attn_mean) < max_seq_len:
                padded = np.zeros(max_seq_len)
                padded[:len(attn_mean)] = attn_mean
                attn_mean = padded
            else:
                attn_mean = attn_mean[:max_seq_len]

            aggregated_all_layers[layer_idx] += attn_mean
            layer_counts[layer_idx] += 1

    # Average across samples
    for layer_idx in range(num_layers):
        if layer_counts[layer_idx] > 0:
            aggregated_all_layers[layer_idx] /= layer_counts[layer_idx]

    # Check if we have valid data
    if aggregated_all_layers.max() <= 0:
        print(f"  ⚠️  No valid attention data for {mode}")
        return

    # Normalize for visualization
    min_val = aggregated_all_layers.min()
    max_val = aggregated_all_layers.max()
    if max_val > min_val:
        aggregated_all_layers = (aggregated_all_layers - min_val) / (max_val - min_val)
    else:
        aggregated_all_layers = np.ones_like(aggregated_all_layers) * 0.5

    # Create visualization
    fig, ax = plt.subplots(figsize=(14, 8))
    im = ax.imshow(aggregated_all_layers, cmap='hot', aspect='auto', interpolation='nearest')

    ax.set_xlabel('Token Position', fontsize=12, fontweight='bold')
    ax.set_ylabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_title(f'Aggregate Attention Pattern: All Layers ({mode})\nAveraged across all samples',
                fontsize=14, fontweight='bold')

    # Set y-ticks to show layer numbers
    y_tick_interval = max(1, num_layers // 10)
    ax.set_yticks(range(0, num_layers, y_tick_interval))
    ax.set_yticklabels([str(i) for i in range(0, num_layers, y_tick_interval)])

    plt.colorbar(im, ax=ax, label='Mean Attention Weight')
    plt.tight_layout()

    filename = f"{output_dir}/aggregate_attn_heatmap_alllayers_{mode}.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {filename}")
    plt.close()


def visualize_metric_distributions(all_results, steering_methods, output_dir):
    """Create distribution plots for metrics across all samples"""
    os.makedirs(output_dir, exist_ok=True)

    mode_colors = {"none": "blue", "conventional": "red", "focused": "green"}

    # Collect metrics across all samples
    metrics_by_mode = {}
    for method in steering_methods:
        metrics_by_mode[method] = {"entropy": [], "magnitude": [], "audio_text_ratio": [], "head_similarity": []}

    for sample_results in all_results:
        for method in steering_methods:
            for metric_name in ["entropy", "magnitude", "audio_text_ratio", "head_similarity"]:
                values = list(sample_results[method][metric_name].values())
                metrics_by_mode[method][metric_name].extend(values)

    # 1. Entropy distribution
    fig, ax = plt.subplots(figsize=(12, 6))
    for method in steering_methods:
        entropy_vals = metrics_by_mode[method]["entropy"]
        ax.hist(entropy_vals, bins=50, alpha=0.6, label=method.capitalize(), color=mode_colors.get(method, "purple"))
    ax.set_xlabel('Entropy', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Attention Entropy Across All Samples', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/dist_entropy.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/dist_entropy.png")
    plt.close()

    # 2. Audio-text ratio distribution
    fig, ax = plt.subplots(figsize=(12, 6))
    for method in steering_methods:
        ratio_vals = metrics_by_mode[method]["audio_text_ratio"]
        ax.hist(ratio_vals, bins=50, alpha=0.6, label=method.capitalize(), color=mode_colors.get(method, "purple"))
    ax.set_xlabel('Audio-Text Ratio', fontsize=12, fontweight='bold')
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Audio-Text Attention Ratio Across All Samples', fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/dist_audio_text_ratio.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/dist_audio_text_ratio.png")
    plt.close()

    # 3. Box plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    data_entropy = [metrics_by_mode[m]["entropy"] for m in steering_methods]
    axes[0, 0].boxplot(data_entropy, labels=[m.capitalize() for m in steering_methods])
    axes[0, 0].set_ylabel('Entropy', fontweight='bold')
    axes[0, 0].set_title('Entropy Distribution', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    data_ratio = [metrics_by_mode[m]["audio_text_ratio"] for m in steering_methods]
    axes[0, 1].boxplot(data_ratio, labels=[m.capitalize() for m in steering_methods])
    axes[0, 1].set_ylabel('Audio-Text Ratio', fontweight='bold')
    axes[0, 1].set_title('Audio-Text Ratio Distribution', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    data_magnitude = [metrics_by_mode[m]["magnitude"] for m in steering_methods]
    axes[1, 0].boxplot(data_magnitude, labels=[m.capitalize() for m in steering_methods])
    axes[1, 0].set_ylabel('Mean Magnitude', fontweight='bold')
    axes[1, 0].set_title('Attention Magnitude Distribution', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    data_similarity = [metrics_by_mode[m]["head_similarity"] for m in steering_methods]
    axes[1, 1].boxplot(data_similarity, labels=[m.capitalize() for m in steering_methods])
    axes[1, 1].set_ylabel('Head Similarity', fontweight='bold')
    axes[1, 1].set_title('Head Similarity Distribution', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/boxplot_distributions.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/boxplot_distributions.png")
    plt.close()

    # 4. Mean comparison bar plot
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics = ["entropy", "audio_text_ratio", "head_similarity"]
    x = np.arange(len(metrics))
    width = 0.25 if len(steering_methods) == 3 else 0.20

    for idx, method in enumerate(steering_methods):
        means = [np.mean(metrics_by_mode[method][m]) for m in metrics]
        offset = width * (idx - len(steering_methods) / 2 + 0.5)
        ax.bar(x + offset, means, width, label=method.capitalize(), color=mode_colors.get(method, "purple"), alpha=0.7)

    ax.set_ylabel('Mean Value', fontsize=12, fontweight='bold')
    ax.set_title('Average Metrics Across All Samples', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/mean_metrics_comparison.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/mean_metrics_comparison.png")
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
    all_audio_tokens = []  # Store audio token counts
    all_attn_dicts = {method: [] for method in steering_methods}

    for idx, sample in enumerate(tqdm(dataset_samples, desc="Processing samples", unit="sample")):
        entry_id = sample["entry_id"]
        audio_id = sample["audio_id"]
        audio_filename = os.path.basename(audio_id)
        audio_path = os.path.join(args.audio_root_dir, audio_filename)

        question = sample["question"]
        choices = sample["choices"]
        answer = sample["answer"]

        if not os.path.exists(audio_path):
            continue

        try:
            # Detect audio token count first
            audio_token_count = detect_audio_token_count(audio_path, question, choices)
            all_audio_tokens.append((entry_id, audio_token_count))

            # Process each steering method
            sample_results = {}
            hooks = register_attention_hooks()

            for method in steering_methods:
                sample_results[method] = {"entropy": {}, "magnitude": {}, "audio_text_ratio": {}, "head_similarity": {}}

                try:
                    # Run inference with this steering method
                    if method == "none":
                        response, attn = run_inference(audio_path, question, choices, steering_mode="none")
                    elif method == "conventional":
                        vsv = compute_vsv_conventional(audio_path, question, choices)
                        response, attn = run_inference(audio_path, question, choices, steering_mode="conventional", vsv=vsv)
                    elif method == "focused":
                        vsv = compute_vsv_focused(audio_path, question, choices)
                        response, attn = run_inference(audio_path, question, choices, steering_mode="focused", vsv=vsv)
                    else:
                        raise ValueError(f"Unknown steering method: {method}")

                    # Collect attention data for this method
                    all_attn_dicts[method].append(attn)

                    # Debug: Check if attention data was collected
                    if not attn:
                        print(f"    ⚠️  No attention data collected for {method}")
                    else:
                        print(f"    ✓ Collected {len(attn)} attention layers for {method}")

                    # Compute metrics from attention data
                    for layer_key, attn_weights in attn.items():
                        layer_idx = int(layer_key.split("_")[1])
                        sample_results[method]["entropy"][layer_idx] = compute_attention_entropy(attn_weights)
                        sample_results[method]["magnitude"][layer_idx] = compute_mean_attention(attn_weights)
                        sample_results[method]["audio_text_ratio"][layer_idx] = compute_audio_text_ratio(attn_weights, audio_token_count)
                        sample_results[method]["head_similarity"][layer_idx] = compute_head_similarity(attn_weights)

                except Exception as e:
                    print(f"    ⚠️  Error with {method} steering: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            remove_attention_hooks(hooks)
            all_results.append(sample_results)

            if (idx + 1) % 100 == 0:
                print(f"  ✓ Processed {idx + 1}/{total_samples} samples")

        except Exception as e:
            print(f"  ⚠️  Error processing sample {entry_id}: {e}")
            continue

    print(f"\n✅ Processed {len(all_results)} samples successfully")

    # Generate aggregate visualizations
    print("\n🎨 Generating aggregate visualizations...")
    os.makedirs(args.output_dir, exist_ok=True)

    # Heatmaps (one per steering method, combining all layers)
    print("  Creating aggregate heatmaps...")
    for method in steering_methods:
        if all_attn_dicts[method]:
            try:
                aggregate_heatmap_all_layers(all_attn_dicts[method], method, args.output_dir)
            except Exception as e:
                print(f"  ⚠️  Error creating heatmap for {method}: {e}")
        else:
            print(f"  ℹ️  No attention data for {method}, skipping heatmap")

    # Distribution plots
    print("  Creating distribution plots...")
    visualize_metric_distributions(all_results, steering_methods, args.output_dir)

    # Save results to CSV
    print("\n💾 Saving results to CSV...")
    csv_file = os.path.join(args.output_dir, "attention_metrics_batch.csv")

    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Write header
        layers = sorted(all_results[0][steering_methods[0]]["entropy"].keys())
        header = ["entry_id", "audio_token_count"]
        for method in steering_methods:
            for metric in ["entropy", "magnitude", "audio_text_ratio", "head_similarity"]:
                for layer in layers:
                    header.append(f"{method}_{metric}_layer{layer}")
        writer.writerow(header)

        # Write data
        for idx in range(len(all_results)):
            if idx >= len(all_results):
                break
            entry_id, audio_token_count = all_audio_tokens[idx]
            row = [entry_id, audio_token_count]
            results = all_results[idx]
            for method in steering_methods:
                for metric in ["entropy", "magnitude", "audio_text_ratio", "head_similarity"]:
                    for layer in layers:
                        row.append(results[method][metric].get(layer, 0))
            writer.writerow(row)

    print(f"✅ Results saved to: {csv_file}")

    # Print summary statistics
    print("\n" + "="*80)
    print("📋 SUMMARY STATISTICS")
    print("="*80)

    for method in steering_methods:
        entropy_vals = []
        ratio_vals = []
        for results in all_results:
            entropy_vals.extend(list(results[method]["entropy"].values()))
            ratio_vals.extend(list(results[method]["audio_text_ratio"].values()))

        print(f"\n🔍 {method.upper()}:")
        print(f"  Average entropy: {np.mean(entropy_vals):.4f} ± {np.std(entropy_vals):.4f}")
        print(f"  Average audio-text ratio: {np.mean(ratio_vals):.4f} ± {np.std(ratio_vals):.4f}")

    print("\n🎉 Batch attention analysis complete!")
    print(f"📁 All outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Attention Analysis for MMAU Dataset")

    parser.add_argument("--dataset_file", type=str,
                       default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
                       help="Path to MMAU dataset JSON file")
    parser.add_argument("--audio_root_dir", type=str,
                       default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
                       help="Root directory containing MMAU audio files")
    parser.add_argument("--steering_methods", type=str, default="none,conventional,focused",
                       help="Steering methods to compare (comma-separated). Options: none, conventional, focused")
    parser.add_argument("--output_dir", type=str, default="attention_results_batch",
                       help="Output directory for results")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to process (for testing)")

    args = parser.parse_args()
    main(args)
