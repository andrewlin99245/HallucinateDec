#!/usr/bin/env python3
"""
Analyze attention proportions to audio vs text tokens with steering vector methods.

Extracts audio token boundaries from the input sequence and calculates:
1. Proportion of attention FROM audio tokens
2. Proportion of attention TO audio tokens
3. Audio-to-audio attention (internal audio focus)
4. Audio-to-text attention (cross-modal focus)
5. Text-to-audio attention (text attending to audio)
6. Text-to-text attention (language model self-attention)

Supports three steering methods:
- none: baseline without steering
- conventional: VSV = (audio+prompt) - (silent+prompt)
- focused: VSV = (audio+prompt+focus) - (audio+minimal)
"""

import os
import json
import torch
import numpy as np
import librosa
import argparse
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Import vector steering modules
from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook

# Global variables
model = None
processor = None
AUDIO_TOKEN_ID = 151646


def initialize_model():
    """Initialize the model and processor globally"""
    global model, processor

    MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
    print("🚀 Initializing model...")

    # Set eager attention BEFORE loading model to enable output_attentions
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
    print("✅ Model initialization complete!")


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


def compute_vsv_conventional(audio_path: str, prompt: str, choices: List[str]):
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


def compute_vsv_focused(audio_path: str, prompt: str, choices: List[str]):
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


def add_vsv_layers_with_beta(vsv: torch.Tensor, base_lambda: float = 0.075, beta: float = 0.0, which_stack: str = "decoder"):
    """Add VSV layers with layer-specific steering"""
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


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    """
    Identify which token positions are audio tokens.

    Audio token ID is 151646 by default.

    Args:
        input_ids: (batch_size, seq_len)

    Returns:
        audio_mask: (batch_size, seq_len) boolean array where True = audio token
    """
    audio_mask = (input_ids == AUDIO_TOKEN_ID).cpu().numpy()
    return audio_mask


def run_forward_with_attention(audio_path: str, prompt: str, choices: List[str],
                               steering_mode: str = "none", vsv: torch.Tensor = None,
                               vsv_lambda: float = 0.075, vsv_beta: float = 0.0) -> Tuple[Dict, np.ndarray]:
    """
    Run forward pass and capture attention patterns with optional steering.

    Args:
        audio_path: Path to audio file
        prompt: Input prompt
        choices: List of answer choices
        steering_mode: "none", "conventional", or "focused"
        vsv: Steering vector (if None and steering_mode != "none", will be computed)
        vsv_lambda: Steering strength
        vsv_beta: Layer-specific scaling factor

    Returns:
        attention_dict: Dictionary of attention weights per layer
        audio_mask: Boolean array indicating audio token positions
    """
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

    # Compute or apply VSV if steering is enabled
    vsv_applied = False
    if steering_mode != "none":
        if vsv is None:
            if steering_mode == "conventional":
                vsv = compute_vsv_conventional(audio_path, prompt, choices)
            elif steering_mode == "focused":
                vsv = compute_vsv_focused(audio_path, prompt, choices)

        add_vsv_layers_with_beta(vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
        vsv_applied = True

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    # Extract attention weights from all layers
    attention_dict = {}
    if hasattr(output, 'attentions') and output.attentions is not None:
        for layer_idx, attn_weights in enumerate(output.attentions):
            attention_dict[f"layer_{layer_idx}"] = attn_weights.detach().cpu()

    # Clean up VSV hooks if applied
    if vsv_applied:
        remove_vsv_layers(model, which_stack="decoder")

    # Get audio mask
    audio_mask = identify_audio_tokens(inputs['input_ids'])

    return attention_dict, audio_mask


def compute_attention_proportions(attention_dict: Dict, audio_mask: np.ndarray) -> Dict:
    """
    Compute attention proportions to audio vs text tokens.

    Args:
        attention_dict: Dictionary of attention weights per layer, shape (batch, heads, seq_len, seq_len)
        audio_mask: Boolean array (batch, seq_len) indicating audio token positions

    Returns:
        Dictionary containing proportions for each layer
    """
    results = {}

    batch_size = list(attention_dict.values())[0].shape[0]
    seq_len = list(attention_dict.values())[0].shape[-1]

    # Ensure audio_mask matches sequence length (in case of padding differences)
    if audio_mask.shape[1] != seq_len:
        # Truncate or pad as needed
        if audio_mask.shape[1] > seq_len:
            audio_mask = audio_mask[:, :seq_len]
        else:
            padding = np.zeros((batch_size, seq_len - audio_mask.shape[1]), dtype=bool)
            audio_mask = np.concatenate([audio_mask, padding], axis=1)

    text_mask = ~audio_mask  # Text token positions

    for layer_name, attn_weights in attention_dict.items():
        # Shape: (batch, heads, seq_len, seq_len)
        batch, heads, seq_len_query, seq_len_key = attn_weights.shape

        # Average over batch and heads for cleaner analysis
        attn_weights_avg = attn_weights.mean(dim=0).mean(dim=0)  # (seq_len, seq_len)

        # Create masks for query and key dimensions
        audio_mask_batch = audio_mask[0]  # Use first sample
        text_mask_batch = text_mask[0]

        # Ensure masks match attention weight dimensions
        audio_mask_batch = audio_mask_batch[:seq_len_query]
        text_mask_batch = text_mask_batch[:seq_len_query]

        audio_mask_key = audio_mask_batch[:seq_len_key]
        text_mask_key = text_mask_batch[:seq_len_key]

        # Attention breakdown
        # 1. Attention FROM audio tokens
        audio_from_audio = attn_weights_avg[audio_mask_batch][:, audio_mask_key].mean().item() if audio_mask_batch.sum() > 0 and audio_mask_key.sum() > 0 else 0
        audio_to_text = attn_weights_avg[audio_mask_batch][:, text_mask_key].mean().item() if audio_mask_batch.sum() > 0 and text_mask_key.sum() > 0 else 0

        # 2. Attention FROM text tokens
        text_to_audio = attn_weights_avg[text_mask_batch][:, audio_mask_key].mean().item() if text_mask_batch.sum() > 0 and audio_mask_key.sum() > 0 else 0
        text_to_text = attn_weights_avg[text_mask_batch][:, text_mask_key].mean().item() if text_mask_batch.sum() > 0 and text_mask_key.sum() > 0 else 0

        # 3. Proportion of attention going TO audio vs text
        total_attention_to_audio = attn_weights_avg[:, audio_mask_key].sum().item()
        total_attention_to_text = attn_weights_avg[:, text_mask_key].sum().item()
        total_attention = total_attention_to_audio + total_attention_to_text

        proportion_to_audio = total_attention_to_audio / total_attention if total_attention > 0 else 0
        proportion_to_text = total_attention_to_text / total_attention if total_attention > 0 else 0

        results[layer_name] = {
            "audio_to_audio": audio_from_audio,
            "audio_to_text": audio_to_text,
            "text_to_audio": text_to_audio,
            "text_to_text": text_to_text,
            "proportion_to_audio": proportion_to_audio,
            "proportion_to_text": proportion_to_text,
            "num_audio_tokens": int(audio_mask_batch.sum()),
            "num_text_tokens": int(text_mask_batch.sum()),
        }

    return results


def visualize_attention_proportions(proportions: Dict, output_dir: str = "attention_proportions"):
    """Visualize attention proportions across layers"""
    os.makedirs(output_dir, exist_ok=True)

    # Extract data for plotting
    layer_nums = [int(k.split('_')[1]) for k in proportions.keys()]
    prop_to_audio = [proportions[f"layer_{i}"]["proportion_to_audio"] for i in layer_nums]
    prop_to_text = [proportions[f"layer_{i}"]["proportion_to_text"] for i in layer_nums]

    # Attention type breakdown
    audio_to_audio = [proportions[f"layer_{i}"]["audio_to_audio"] for i in layer_nums]
    audio_to_text = [proportions[f"layer_{i}"]["audio_to_text"] for i in layer_nums]
    text_to_audio = [proportions[f"layer_{i}"]["text_to_audio"] for i in layer_nums]
    text_to_text = [proportions[f"layer_{i}"]["text_to_text"] for i in layer_nums]

    # Figure 1: Proportion of attention going TO audio vs text
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(layer_nums, prop_to_audio, 'o-', linewidth=2, markersize=6, label='Attention TO Audio', color='#FF6B6B')
    ax.plot(layer_nums, prop_to_text, 's-', linewidth=2, markersize=6, label='Attention TO Text', color='#4ECDC4')
    ax.set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Proportion of Attention', fontsize=12, fontweight='bold')
    ax.set_title('Attention Distribution: Audio vs Text Tokens', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(f"{output_dir}/attention_to_audio_vs_text.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/attention_to_audio_vs_text.png")
    plt.close()

    # Figure 2: Attention type breakdown (stacked bar chart)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(layer_nums))
    width = 0.6

    ax.bar(x, audio_to_audio, width, label='Audio→Audio', color='#FF6B6B', alpha=0.8)
    ax.bar(x, audio_to_text, width, bottom=audio_to_audio, label='Audio→Text', color='#FFA500', alpha=0.8)

    bottom = np.array(audio_to_audio) + np.array(audio_to_text)
    ax.bar(x, text_to_audio, width, bottom=bottom, label='Text→Audio', color='#4ECDC4', alpha=0.8)

    bottom = bottom + np.array(text_to_audio)
    ax.bar(x, text_to_text, width, bottom=bottom, label='Text→Text', color='#45B7D1', alpha=0.8)

    ax.set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Attention Weight', fontsize=12, fontweight='bold')
    ax.set_title('Attention Type Breakdown by Layer', fontsize=14, fontweight='bold')
    ax.set_xticks(x[::2])
    ax.set_xticklabels(layer_nums[::2])
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/attention_type_breakdown.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/attention_type_breakdown.png")
    plt.close()

    # Figure 3: Cross-modal attention (text attending to audio)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(layer_nums, text_to_audio, 'o-', linewidth=2, markersize=6, label='Text→Audio', color='#FF6B6B')
    ax.fill_between(layer_nums, text_to_audio, alpha=0.3, color='#FF6B6B')
    ax.set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Attention Weight', fontsize=12, fontweight='bold')
    ax.set_title('Cross-Modal Attention: Text Attending to Audio Tokens', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/text_to_audio_attention.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/text_to_audio_attention.png")
    plt.close()


def load_mmau_dataset(dataset_path: str, limit: int = None) -> List[Dict]:
    """Load MMAU mini dataset"""
    with open(dataset_path, 'r') as f:
        data = json.load(f)

    if limit:
        data = data[:limit]

    return data


def process_dataset(dataset: List[Dict], steering_methods: List[str] = ["none", "conventional", "focused"],
                   base_dir: str = "/work/andrew99245/audios/MMAU/MMAUaudio",
                   output_dir: str = "attention_dataset_results") -> Dict:
    """Process entire dataset and compute aggregate metrics"""
    global model, processor

    os.makedirs(output_dir, exist_ok=True)

    # Initialize storage for aggregate metrics
    aggregate_results = {method: {} for method in steering_methods}
    detailed_results = {method: [] for method in steering_methods}

    # Initialize layer storage
    for method in steering_methods:
        for layer_idx in range(32):  # Assuming 32 layers
            aggregate_results[method][f"layer_{layer_idx}"] = {
                "proportion_to_audio": [],
                "proportion_to_text": [],
                "audio_to_audio": [],
                "audio_to_text": [],
                "text_to_audio": [],
                "text_to_text": [],
            }

    print(f"\n📊 Processing {len(dataset)} samples with {len(steering_methods)} steering methods...")
    print(f"Steering methods: {steering_methods}\n")

    for sample_idx, sample in enumerate(tqdm(dataset, desc="Processing samples")):
        # Extract filename and determine which subdirectory (test-mini-audios or test-audios)
        audio_filename = sample['audio_id'].split('/')[-1]
        # Try test-mini-audios first, then test-audios
        audio_path = os.path.join(base_dir, 'test-mini-audios', audio_filename)
        if not os.path.exists(audio_path):
            audio_path = os.path.join(base_dir, 'test-audios', audio_filename)

        if not os.path.exists(audio_path):
            print(f"⚠️  Skipping {audio_path} - file not found")
            continue

        #prompt = sample['question'] + "\n" + "Given the question, focus on the most relevant parts of the audio, then answer the question."
        prompt = "Focus on the audio. " + sample['question']
        choices = sample['choices']

        for method in steering_methods:
            try:
                # Run forward pass with attention
                attention_dict, audio_mask = run_forward_with_attention(
                    audio_path, prompt, choices,
                    steering_mode=method,
                    vsv_lambda=0.075,
                    vsv_beta=0.0
                )

                # Compute proportions
                proportions = compute_attention_proportions(attention_dict, audio_mask)

                # Store detailed results
                detailed_results[method].append({
                    "sample_id": sample['id'],
                    "proportions": proportions
                })

                # Accumulate aggregate metrics
                for layer_name, layer_data in proportions.items():
                    aggregate_results[method][layer_name]["proportion_to_audio"].append(
                        layer_data["proportion_to_audio"]
                    )
                    aggregate_results[method][layer_name]["proportion_to_text"].append(
                        layer_data["proportion_to_text"]
                    )
                    aggregate_results[method][layer_name]["audio_to_audio"].append(
                        layer_data["audio_to_audio"]
                    )
                    aggregate_results[method][layer_name]["audio_to_text"].append(
                        layer_data["audio_to_text"]
                    )
                    aggregate_results[method][layer_name]["text_to_audio"].append(
                        layer_data["text_to_audio"]
                    )
                    aggregate_results[method][layer_name]["text_to_text"].append(
                        layer_data["text_to_text"]
                    )

            except Exception as e:
                print(f"❌ Error processing sample {sample['id']} with method {method}: {e}")
                continue

    # Compute mean and std for aggregate metrics
    final_aggregate = {method: {} for method in steering_methods}
    for method in steering_methods:
        for layer_idx in range(32):
            layer_name = f"layer_{layer_idx}"
            layer_data = aggregate_results[method][layer_name]

            final_aggregate[method][layer_name] = {
                "proportion_to_audio_mean": np.mean(layer_data["proportion_to_audio"]) if layer_data["proportion_to_audio"] else 0,
                "proportion_to_audio_std": np.std(layer_data["proportion_to_audio"]) if layer_data["proportion_to_audio"] else 0,
                "proportion_to_text_mean": np.mean(layer_data["proportion_to_text"]) if layer_data["proportion_to_text"] else 0,
                "proportion_to_text_std": np.std(layer_data["proportion_to_text"]) if layer_data["proportion_to_text"] else 0,
                "audio_to_audio_mean": np.mean(layer_data["audio_to_audio"]) if layer_data["audio_to_audio"] else 0,
                "audio_to_text_mean": np.mean(layer_data["audio_to_text"]) if layer_data["audio_to_text"] else 0,
                "text_to_audio_mean": np.mean(layer_data["text_to_audio"]) if layer_data["text_to_audio"] else 0,
                "text_to_text_mean": np.mean(layer_data["text_to_text"]) if layer_data["text_to_text"] else 0,
            }

    return final_aggregate


def visualize_aggregate_metrics(aggregate_results: Dict, output_dir: str = "attention_dataset_results"):
    """Visualize aggregate metrics comparing steering methods"""
    os.makedirs(output_dir, exist_ok=True)

    steering_methods = list(aggregate_results.keys())
    layer_nums = list(range(32))

    # Figure 1: Proportion to audio comparison across methods
    fig, ax = plt.subplots(figsize=(14, 7))
    colors = {'none': '#FF6B6B', 'conventional': '#4ECDC4', 'focused': '#95E1D3'}

    for method in steering_methods:
        prop_to_audio = [aggregate_results[method][f"layer_{i}"]["proportion_to_audio_mean"] for i in layer_nums]
        ax.plot(layer_nums, prop_to_audio, 'o-', linewidth=2.5, markersize=6,
               label=method.capitalize(), color=colors.get(method, None), alpha=0.8)

    ax.set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Proportion of Attention', fontsize=12, fontweight='bold')
    ax.set_title('Attention to Audio Tokens: Comparison Across Steering Methods', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(f"{output_dir}/aggregate_attention_to_audio.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/aggregate_attention_to_audio.png")
    plt.close()

    # Figure 2: Cross-modal attention (text to audio) comparison
    fig, ax = plt.subplots(figsize=(14, 7))

    for method in steering_methods:
        text_to_audio = [aggregate_results[method][f"layer_{i}"]["text_to_audio_mean"] for i in layer_nums]
        ax.plot(layer_nums, text_to_audio, 'o-', linewidth=2.5, markersize=6,
               label=method.capitalize(), color=colors.get(method, None), alpha=0.8)

    ax.set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Attention Weight', fontsize=12, fontweight='bold')
    ax.set_title('Cross-Modal Attention (Text→Audio): Comparison Across Steering Methods', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/aggregate_text_to_audio.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/aggregate_text_to_audio.png")
    plt.close()

    # Figure 3: Attention type breakdown for each method
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for method_idx, method in enumerate(steering_methods):
        ax = axes[method_idx]
        x = np.arange(len(layer_nums))
        width = 0.6

        audio_to_audio = [aggregate_results[method][f"layer_{i}"]["audio_to_audio_mean"] for i in layer_nums]
        audio_to_text = [aggregate_results[method][f"layer_{i}"]["audio_to_text_mean"] for i in layer_nums]
        text_to_audio = [aggregate_results[method][f"layer_{i}"]["text_to_audio_mean"] for i in layer_nums]
        text_to_text = [aggregate_results[method][f"layer_{i}"]["text_to_text_mean"] for i in layer_nums]

        ax.bar(x, audio_to_audio, width, label='Audio→Audio', color='#FF6B6B', alpha=0.8)
        ax.bar(x, audio_to_text, width, bottom=audio_to_audio, label='Audio→Text', color='#FFA500', alpha=0.8)

        bottom = np.array(audio_to_audio) + np.array(audio_to_text)
        ax.bar(x, text_to_audio, width, bottom=bottom, label='Text→Audio', color='#4ECDC4', alpha=0.8)

        bottom = bottom + np.array(text_to_audio)
        ax.bar(x, text_to_text, width, bottom=bottom, label='Text→Text', color='#45B7D1', alpha=0.8)

        ax.set_xlabel('Layer Index', fontsize=11, fontweight='bold')
        ax.set_ylabel('Mean Attention Weight', fontsize=11, fontweight='bold')
        ax.set_title(f'{method.capitalize()} Steering', fontsize=12, fontweight='bold')
        ax.set_xticks(x[::4])
        ax.set_xticklabels(layer_nums[::4])
        ax.grid(True, alpha=0.3, axis='y')

        if method_idx == 2:
            ax.legend(fontsize=10, loc='upper left')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/aggregate_attention_type_breakdown.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/aggregate_attention_type_breakdown.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Analyze attention to audio vs text tokens with steering methods")
    parser.add_argument("--dataset", type=str, default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
                       help="Path to MMAU dataset")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples to process")
    parser.add_argument("--audio-path", type=str, default=None, help="Single audio file path (overrides dataset)")
    parser.add_argument("--prompt", type=str, default=None, help="Input prompt (for single audio)")
    parser.add_argument("--choices", type=str, nargs='+', default=None, help="Answer choices (for single audio)")
    parser.add_argument("--steering-methods", type=str, nargs='+',
                       default=["none"],
                       help="Steering methods to use")
    parser.add_argument("--output-dir", type=str, default="attention_dataset_results_prefix", help="Output directory")

    args = parser.parse_args()

    initialize_model()

    # Single sample mode
    if args.audio_path:
        print(f"\n📊 Analyzing attention patterns (single sample)...")
        print(f"  Audio: {args.audio_path}")
        print(f"  Prompt: {args.prompt}")

        for method in args.steering_methods:
            print(f"\n  [{method.upper()}]")
            attention_dict, audio_mask = run_forward_with_attention(
                args.audio_path, args.prompt, args.choices, steering_mode=method
            )
            proportions = compute_attention_proportions(attention_dict, audio_mask)

            # Print summary
            print(f"  {'Layer':<8} {'→Audio':<12} {'→Text':<12} {'Text→Audio':<15}")
            print("  " + "-" * 50)
            for layer_idx in sorted([int(k.split('_')[1]) for k in proportions.keys()]):
                layer_name = f"layer_{layer_idx}"
                p = proportions[layer_name]
                print(f"  Layer {layer_idx:<2} {p['proportion_to_audio']:.4f}     {p['proportion_to_text']:.4f}     {p['text_to_audio']:.6f}")

        visualize_attention_proportions(proportions, args.output_dir)

    # Dataset mode
    else:
        print(f"\n📊 Processing MMAU dataset with multiple steering methods...")

        # Load dataset
        dataset = load_mmau_dataset(args.dataset, limit=args.limit)
        print(f"✅ Loaded {len(dataset)} samples from {args.dataset}")

        # Process dataset
        aggregate_results = process_dataset(dataset, steering_methods=args.steering_methods, output_dir=args.output_dir)

        # Visualize aggregate results
        visualize_aggregate_metrics(aggregate_results, args.output_dir)

        # Save aggregate results
        results_file = os.path.join(args.output_dir, "aggregate_attention_metrics.json")
        with open(results_file, 'w') as f:
            # Convert to serializable format
            results_to_save = {}
            for method, layers_data in aggregate_results.items():
                results_to_save[method] = {}
                for layer_name, layer_data in layers_data.items():
                    results_to_save[method][layer_name] = {
                        k: float(v) if isinstance(v, (np.floating, np.ndarray)) else v
                        for k, v in layer_data.items()
                    }
            json.dump(results_to_save, f, indent=2)

        print(f"\n✅ Saved aggregate results to: {results_file}")
        print(f"✅ All outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
