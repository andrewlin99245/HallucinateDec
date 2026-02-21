#!/usr/bin/env python3
"""
Visualize real attention heatmaps with actual audio files.
"""

import os
import torch
import numpy as np
import librosa
import matplotlib.pyplot as plt
from glob import glob
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook

# Global variables
model = None
processor = None

def initialize_model():
    """Initialize the model"""
    global model, processor
    MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
    print("🚀 Initializing model...")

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
    print("✅ Model initialized!")

def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to mono"""
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)

def run_forward_with_attention(audio_path, prompt="Analyze this audio.", steering_mode="none", vsv=None, vsv_lambda=0.075):
    """Run forward pass and capture raw attention weights"""
    global model, processor

    audio, sr = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))

    messages = [
        {"role": "user", "content": [
            {"type": "audio", "audio_url": audio_path},
            {"type": "text", "text": prompt},
        ]},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = inputs.to(model.device).to(model.dtype)

    vsv_applied = False
    if steering_mode != "none" and vsv is not None:
        layers = get_layers(model, which_stack="decoder")
        layers, vsv_sliced = _slice_layers_and_vsv(layers, vsv, tar_layers=None)
        handles = []
        for i, blk in enumerate(layers):
            h = blk.register_forward_hook(_make_vsv_hook(vsv_sliced[i], vsv_lambda, layer_idx=i))
            handles.append(h)
        if not hasattr(model, "_vsv_handles"):
            model._vsv_handles = []
        model._vsv_handles.extend(handles)
        vsv_applied = True

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    # Extract and process attention weights
    attention_dict = {}
    if hasattr(output, 'attentions') and output.attentions is not None:
        for layer_idx, attn_weights in enumerate(output.attentions):
            # Shape: (batch_size, num_heads, seq_len, seq_len)
            # Average over batch and heads to get (seq_len, seq_len)
            attn_avg = attn_weights[0].mean(dim=0).detach().cpu().numpy()
            attention_dict[f"layer_{layer_idx}"] = attn_avg

    if vsv_applied:
        remove_vsv_layers(model, which_stack="decoder")

    return attention_dict

def compute_vsv_conventional(audio_path):
    """Compute conventional steering vector"""
    global model, processor

    audio, sr = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    silent_audio = np.zeros_like(audio)

    prompt = "Describe the audio."

    messages_pos = [{"role": "user", "content": [
        {"type": "audio", "audio_url": audio_path},
        {"type": "text", "text": prompt},
    ]}]

    text_pos = processor.apply_chat_template(messages_pos, tokenize=False, add_generation_prompt=True)
    pos_inputs = processor(text=text_pos, audio=[audio], sampling_rate=16000, return_tensors="pt", padding=True)
    pos_inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in pos_inputs.items()}

    messages_neg = [{"role": "user", "content": [
        {"type": "audio", "audio_url": audio_path},
        {"type": "text", "text": prompt},
    ]}]

    text_neg = processor.apply_chat_template(messages_neg, tokenize=False, add_generation_prompt=True)
    neg_inputs = processor(text=text_neg, audio=[silent_audio], sampling_rate=16000, return_tensors="pt", padding=True)
    neg_inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in neg_inputs.items()}

    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list)
        vsv = vsv.to(model.device)

    return vsv

def visualize_attention_heatmaps(baseline_attn, steered_attn, layer_indices=[0, 5, 15, 25, 30], title="", save_path=""):
    """Visualize actual attention heatmaps side-by-side"""
    num_layers = len(layer_indices)
    fig, axes = plt.subplots(2, num_layers, figsize=(24, 8))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for idx, layer_num in enumerate(layer_indices):
        layer_key = f"layer_{layer_num}"

        if layer_key not in baseline_attn or layer_key not in steered_attn:
            continue

        # Baseline attention
        baseline = baseline_attn[layer_key]
        # Limit size for visualization
        if baseline.shape[0] > 100:
            baseline = baseline[:100, :100]

        im1 = axes[0, idx].imshow(baseline, cmap='magma', aspect='auto')
        axes[0, idx].set_title(f'Baseline Layer {layer_num}\n({baseline.shape[0]}x{baseline.shape[1]})')
        axes[0, idx].set_xlabel('Key positions')
        axes[0, idx].set_ylabel('Query positions')
        plt.colorbar(im1, ax=axes[0, idx])

        # Steered attention
        steered = steered_attn[layer_key]
        if steered.shape[0] > 100:
            steered = steered[:100, :100]

        im2 = axes[1, idx].imshow(steered, cmap='magma', aspect='auto')
        axes[1, idx].set_title(f'Steered Layer {layer_num}\n({steered.shape[0]}x{steered.shape[1]})')
        axes[1, idx].set_xlabel('Key positions')
        axes[1, idx].set_ylabel('Query positions')
        plt.colorbar(im2, ax=axes[1, idx])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
    plt.close()

def visualize_attention_difference(baseline_attn, steered_attn, layer_indices=[0, 5, 15, 25, 30], title="", save_path=""):
    """Visualize the DIFFERENCE between baseline and steered attention"""
    num_layers = len(layer_indices)
    fig, axes = plt.subplots(1, num_layers, figsize=(24, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for idx, layer_num in enumerate(layer_indices):
        layer_key = f"layer_{layer_num}"

        if layer_key not in baseline_attn or layer_key not in steered_attn:
            continue

        baseline = baseline_attn[layer_key]
        steered = steered_attn[layer_key]

        # Limit size
        if baseline.shape[0] > 100:
            baseline = baseline[:100, :100]
            steered = steered[:100, :100]

        diff = np.abs(steered - baseline)

        im = axes[idx].imshow(diff, cmap='hot', aspect='auto')
        axes[idx].set_title(f'Attention Change Layer {layer_num}\nMax Δ: {diff.max():.3f}')
        axes[idx].set_xlabel('Key positions')
        axes[idx].set_ylabel('Query positions')
        plt.colorbar(im, ax=axes[idx])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
    plt.close()

def main():
    initialize_model()
    output_dir = "attention_visualizations_real"
    os.makedirs(output_dir, exist_ok=True)

    # Get audio files
    audio_files = sorted(glob("/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios/*.wav"))[:3]

    print(f"\n📊 Generating attention visualizations for {len(audio_files)} samples...")

    for sample_idx, audio_path in enumerate(audio_files):
        print(f"\n  Processing sample {sample_idx+1}/{len(audio_files)}: {os.path.basename(audio_path)}")

        # Get baseline attention
        print(f"    - Running baseline (no steering)...")
        baseline_attn = run_forward_with_attention(audio_path, steering_mode="none")

        # Get conventional steering VSV
        print(f"    - Computing steering vector...")
        vsv_conv = compute_vsv_conventional(audio_path)

        # Get conventional steered attention
        print(f"    - Running with steering...")
        steered_attn_conv = run_forward_with_attention(audio_path, steering_mode="conventional", vsv=vsv_conv)

        sample_dir = os.path.join(output_dir, f"sample_{sample_idx:02d}_{os.path.basename(audio_path).split('.')[0][:16]}")
        os.makedirs(sample_dir, exist_ok=True)

        # Visualizations
        visualize_attention_heatmaps(
            baseline_attn, steered_attn_conv,
            layer_indices=[0, 5, 15, 25, 31],
            title=f"Sample {sample_idx}: Attention Patterns (Baseline vs Conventional Steering)",
            save_path=os.path.join(sample_dir, "heatmaps_comparison.png")
        )

        visualize_attention_difference(
            baseline_attn, steered_attn_conv,
            layer_indices=[0, 5, 15, 25, 31],
            title=f"Sample {sample_idx}: Attention Change Magnitude",
            save_path=os.path.join(sample_dir, "attention_differences.png")
        )

    print(f"\n✅ All visualizations saved to {output_dir}/")

if __name__ == "__main__":
    main()
