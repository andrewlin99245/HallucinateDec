#!/usr/bin/env python3
"""
MMAU-based hallucination inference adapted from Clotho_Qwen_inf.py.
This implementation:
- Uses MMAU audio understanding dataset for audio files and metadata
- Processes audio files from MMAU audio directory
- Compatible with MMAU JSON format (id, audio_id, dataset, task, split, category, sub-category, difficulty)
- Supports vector steering for audio hallucination mitigation
- Does NOT store steering vectors (use MMAU_Qwen_inf_collection.py for vector collection)
- Grid search functionality has been removed
- When enabled, locates the original-length audio chunk with the largest attention proportion change (VSV vs baseline) and reports its overlap with the true audio segment
- Attention aggregation uses only non-audio queries after the audio block to reduce causal bias
"""

import os
import csv
import json
import argparse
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
PROMPT_TEXT = "Focus on the meaningful part of the audio."

# Global variables for model and processor


def initialize_model():
    """Initialize the model and processor globally"""
    global model, processor

    MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"

    print("🚀 Initializing model...")

    print("  📦 Loading configuration...")
    config = Qwen2AudioConfig.from_pretrained(MODEL_PATH)
    config.attn_implementation = "eager"

    print("  🤖 Loading model (this may take a few minutes)...")
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        config=config,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
    ).eval()

    print("  🔧 Loading processor...")
    processor = AutoProcessor.from_pretrained(MODEL_PATH)

    print("✅ Model initialization complete!")

def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to mono by averaging channels."""
    if audio.ndim == 1:
        return audio
    # Average across channels (axis 0 if (channels, samples), else last axis)
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def _add_noise_padding(audio: np.ndarray) -> np.ndarray:
    """
    Prefix and suffix audio with noise whose combined duration and energy
    match the original audio.
    """
    if audio.size == 0:
        return audio

    audio = np.asarray(audio, dtype=np.float32)
    original_len = audio.shape[-1]
    if original_len == 0:
        return audio

    # Create total noise of the same length as the original audio
    total_noise = np.random.normal(0.0, 1.0, original_len).astype(np.float32)

    # Scale noise so its total energy matches the audio energy
    audio_energy = float(np.sum(np.square(audio)))
    noise_energy = float(np.sum(np.square(total_noise)))
    scale = np.sqrt(audio_energy / noise_energy)
    total_noise *= scale
    # Split noise so original audio is centered in the padded clip (half noise before/after).
    noise1_len = original_len // 2
    noise2_len = original_len - noise1_len
    noise1 = total_noise[:noise1_len]
    noise2 = total_noise[noise1_len:noise1_len + noise2_len]
    return np.concatenate([noise1, audio, noise2]).astype(np.float32)


def load_audio_variants(audio_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load mono 16k audio and return both raw and noise-padded versions."""
    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    padded_audio = _add_noise_padding(audio)
    return audio, padded_audio


def apply_strong_lowpass(audio: np.ndarray, sr: int, cutoff_hz: float = 600.0) -> np.ndarray:
    """
    Apply a strong low-pass filter by aggressively downsampling and upsampling.
    This approach avoids extra dependencies while producing a heavily smoothed signal.
    """
    if audio.size == 0:
        return audio

    target_sr = int(min(sr, max(2 * cutoff_hz, 800)))
    if target_sr >= sr:
        return audio

    # Downsample then upsample to original rate to emphasize low frequencies.
    lowpassed = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
    restored = librosa.resample(lowpassed, orig_sr=target_sr, target_sr=sr)
    return np.asarray(restored, dtype=np.float32)


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    """Return boolean mask for audio tokens in the input sequence."""
    return (input_ids == AUDIO_TOKEN_ID).cpu().numpy()


def get_post_audio_text_query_positions(audio_mask: np.ndarray) -> np.ndarray:
    """Return positions of non-audio tokens strictly after the last audio token."""
    if audio_mask is None or audio_mask.size == 0:
        return np.array([], dtype=int)
    audio_positions = np.where(audio_mask[0])[0]
    if len(audio_positions) == 0:
        return np.array([], dtype=int)
    last_audio_pos = int(audio_positions[-1])
    seq_len = audio_mask.shape[1]
    positions = np.arange(seq_len)
    text_after = (positions > last_audio_pos) & (~audio_mask[0])
    return positions[text_after]


def precompute_col_sums(attn_dict: Dict[str, torch.Tensor],
                        query_positions: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Precompute per-layer column sums of mean attention (optionally over a query subset)."""
    col_sums = {}
    for layer_name, attn in attn_dict.items():
        attn_avg = attn.mean(dim=0).mean(dim=0)  # (seq_len, seq_len)
        if query_positions is not None and len(query_positions):
            attn_avg = attn_avg[query_positions, :]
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


def find_best_window(audio_positions: np.ndarray, base_cols: Dict[str, np.ndarray], focus_cols: Dict[str, np.ndarray]) -> Tuple[int, int, float, Dict[str, float]]:
    """
    Slide a half-length window (len(audio_positions)//2) and find the window with max proportion gain (focus - base).
    Mirrors attention_window_vsv.py.
    """
    if len(audio_positions) == 0:
        return 0, 0, 0.0, {}

    window_size = max(1, len(audio_positions) // 2)
    layer_names = list(base_cols.keys())

    base_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in base_cols.items()}
    focus_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in focus_cols.items()}

    best_gain = -1e9
    best_start = 0
    best_layer_gain: Dict[str, float] = {}
    print(len(audio_positions))
    for start in range(0, len(audio_positions) - window_size + 1):
        end = start + window_size
        #print(end)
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
        #print(np.mean(base_props))
        gain = float(np.mean(focus_props) - np.mean(base_props))
        #print(f"Window {start}-{end}: Gain={gain:.6f}")
        if gain > best_gain:
            best_gain = gain
            best_start = start
            best_layer_gain = layer_gain

    best_end = best_start + window_size
    if best_gain == -1e9:
        best_gain = 0.0
    print(f"Best window: {best_start}-{best_end} with gain {best_gain:.6f}")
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
    print(overlap_pct)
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
    # Move tensors to model device/dtype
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


def get_audio_token_positions_from_array(audio: np.ndarray, prompt: str, audio_path: str) -> np.ndarray:
    """Return token positions corresponding to audio for a given prompt/audio array."""
    messages = build_messages(include_audio=True, wav_path=audio_path, prompt=prompt)
    inputs = build_inputs(messages, audio=audio, sr=16000)
    audio_mask = identify_audio_tokens(inputs["input_ids"])
    return np.where(audio_mask[0])[0]


def compute_vsv_for_audio(audio_path, prompt, audio_override: Optional[np.ndarray] = None):
    """
    Compute VSV as average of two contrast pairs:
    VSV = 0.5 * VSV1 + 0.5 * VSV2 where:
    - VSV1: (original audio + vp_prompt) - (original audio + vn_prompt)
    - VSV2: (original audio + prompt) - (silent audio + prompt)
    """
    global model, processor, verbose_progress

    if verbose_progress:
        print("    🎯 Computing averaged vector steering vector...")

    # Load audio and ensure mono
    if audio_override is not None:
        audio = np.asarray(audio_override, dtype=np.float32)
        sr = 16000
    else:
        audio, sr = librosa.load(audio_path, sr=16000)
        audio = _ensure_mono(np.array(audio, dtype=np.float32))
        audio = _add_noise_padding(audio)

    # Create silent audio
    silent_audio = np.zeros_like(audio)

    # Prompts for VSV computation
    #vp_prompt = prompt + "\n" + "\n" + "Focus on the most relevant parts of the audio to the question."
    vp_prompt = "Focus on the meaningful part of the audio."
    vn_prompt = "Focus on the entire audio."
    #print(vp_prompt)
    #if verbose_progress:
    #    print(f"    📝 Vp prompt: {vp_prompt[:60]}...")
    #    print(f"    📝 Vn prompt: {vn_prompt}")
    #    print(f"    📝 Inference prompt: {prompt[:60]}...")

    # ========== VSV1: (audio + vp_prompt) - (audio + vn_prompt) ==========
    messages_pos1 = build_messages(include_audio=True, wav_path=audio_path, prompt=vp_prompt)
    pos_inputs1 = build_inputs(messages_pos1, audio=audio, sr=16000)

    messages_neg1 = build_messages(include_audio=True, wav_path=audio_path, prompt=vn_prompt)
    neg_inputs1 = build_inputs(messages_neg1, audio=audio, sr=16000)

    with torch.no_grad():
       kwargs_list1 = [[neg_inputs1, pos_inputs1]]
       vsv1 = obtain_vsv(model, kwargs_list1)
       vsv1 = vsv1.to(model.device)

    # ========== VSV2: (audio + prompt) - (silent + prompt) ==========
    # messages_pos2 = build_messages(include_audio=True, wav_path=audio_path, prompt=prompt)
    # pos_inputs2 = build_inputs(messages_pos2, audio=audio, sr=16000)

    # messages_neg2 = build_messages(include_audio=True, wav_path=audio_path, prompt=prompt)
    # neg_inputs2 = build_inputs(messages_neg2, audio=silent_audio, sr=16000)

    # with torch.no_grad():
    #     kwargs_list2 = [[neg_inputs2, pos_inputs2]]
    #     vsv2 = obtain_vsv(model, kwargs_list2)
    #     vsv2 = vsv2.to(model.device)

    # ========== Compute per-layer cosine similarity ==========
    # vsv1 and vsv2 have shape [num_layers, hidden_dim]
    #layer_cosine_sims = []
    #for layer_idx in range(vsv1.shape[0]):
    #    v1 = vsv1[layer_idx].flatten()
    #    v2 = vsv2[layer_idx].flatten()
    #    cos_sim = torch.nn.functional.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
    #    layer_cosine_sims.append(cos_sim)

    # ========== Average the two VSVs ==========
    #vsv = (vsv1 + vsv2) / 2.0

    #if verbose_progress:
    #    print(f"    ✅ VSV computed with shape: {vsv.shape}")
    #    print(f"    ✅ VSV is average of two contrasts")

    return vsv1

def add_vsv_layers_with_beta(model, vsv, base_lambda, beta, which_stack="decoder"):
    """
    Add VSV layers with layer-specific steering strength based on beta parameter.
    For Qwen2Audio layers 0-31:
    - Layers 14-29: multiplier = (1 + beta)
    - Other layers: multiplier = (1 - beta)
    Final steering strength = base_lambda * multiplier
    """
    layers = get_layers(model, which_stack=which_stack)
    layers, vsv = _slice_layers_and_vsv(layers, vsv, tar_layers=None)

    handles = []
    for i, blk in enumerate(layers):
        # Calculate layer-specific multiplier
        if 14 <= i <= 29:  # Layers 14-29
            multiplier = 1 + beta
        else:  # Other layers (0-13, 30-31)
            multiplier = 1 - beta

        layer_lambda = base_lambda * multiplier

        # Create hook with layer-specific lambda
        h = blk.register_forward_hook(_make_vsv_hook(vsv[i], layer_lambda, layer_idx=i))
        handles.append(h)

    # Store handles for later removal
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

def build_prompt(prompt: str) -> str:
    """Construct the generation prompt."""
    return prompt.strip()


def analyze_attention_change(audio_path: str, prompt: str, raw_audio: np.ndarray, padded_audio: np.ndarray,
                             vsv: Optional[torch.Tensor], vsv_lambda: float, vsv_beta: float) -> Dict:
    """
    Find the chunk (same token length as original audio) with the largest proportion change
    between baseline and VSV attention, and compute its overlap with the original audio segment.
    """
    if padded_audio is None or padded_audio.size == 0:
        return {}

    # Baseline attention
    attn_base, audio_mask = run_forward_with_attn(
        audio_path, prompt, padded_audio, apply_vsv=False, vsv=None, vsv_lambda=vsv_lambda, vsv_beta=vsv_beta
    )
    audio_positions = np.where(audio_mask[0])[0]
    query_positions = get_post_audio_text_query_positions(audio_mask)
    base_cols = precompute_col_sums(attn_base, query_positions=query_positions)

    # Focus/VSV attention (fallback to baseline if VSV is unavailable)
    focus_cols = base_cols
    if vsv is not None:
        attn_focus, _ = run_forward_with_attn(
            audio_path, prompt, padded_audio, apply_vsv=True, vsv=vsv, vsv_lambda=vsv_lambda, vsv_beta=vsv_beta
        )
        focus_cols = precompute_col_sums(attn_focus, query_positions=query_positions)

    # Original span assumption: noise length equals audio length, audio is centered.
    total_tokens = len(audio_positions)
    orig_token_len = total_tokens // 2
    original_start_idx = (total_tokens - orig_token_len) // 2 if total_tokens > 0 else 0

    # Find window with maximum change using half-length window (align with attention_window_vsv)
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
        "base_window_metrics": base_metrics,
        "focus_window_metrics": focus_metrics,
        "overlap": overlap_stats,
    }

def inference(audio_path, prompt, entry_id=None, collect_attention: bool = False):
    """
    Perform inference on audio with the given prompt.
    Returns the model response string.
    Supports vector steering if enabled.
    Note: Steering vectors are NOT stored (use MMAU_Qwen_inf_collection.py for that).
    """
    global model, processor, verbose_progress, vsv_enabled, vsv_lambda, vsv_beta

    if model is None or processor is None:
        initialize_model()

    attention_entry = None
    if verbose_progress:
        print(f"  🎵 Processing: {os.path.basename(audio_path)}")

    vsv_applied = False
    vsv = None
    try:
        # Prepare audio upfront to reuse for generation and attention analysis
        raw_audio, padded_audio = load_audio_variants(audio_path)

        # Build the prompt from the fixed prompt text
        prompt_text = build_prompt(prompt)

        if verbose_progress:
            print(f"    📝 Prompt:\n{prompt_text}")

        # Apply vector steering if enabled
        if vsv_enabled:
            if verbose_progress:
                print("    🎯 Applying vector steering...")

            # Compute VSV for this specific audio using the exact generation prompt
            vsv = compute_vsv_for_audio(audio_path, prompt_text, audio_override=padded_audio)

            # Print layer-wise cosine similarities
            #print(f"Layer-wise cosine similarity (VSV1 vs VSV2): {[f'{s:.4f}' for s in layer_cosine_sims]}")
            #print(f"Mean cosine similarity: {np.mean(layer_cosine_sims):.4f}")
            # Inject VSV with layer-specific steering strength
            add_vsv_layers_with_beta(model, vsv=vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
            vsv_applied = True

            if verbose_progress:
                print(f"    ✅ Vector steering applied with λ={vsv_lambda}, β={vsv_beta}")
                print(f"        Layers 14-29: λ×(1+β) = {vsv_lambda * (1 + vsv_beta):.4f}")
                print(f"        Other layers: λ×(1-β) = {vsv_lambda * (1 - vsv_beta):.4f}")

        # Build messages in the expected format
        messages = [
            {"role": "user", "content": [
                {"type": "audio", "audio_url": audio_path},
                {"type": "text", "text": prompt_text},
            ]},
        ]
        #print(prompt_text)
        if verbose_progress:
            print("    📝 Applying chat template...")
        # Apply chat template
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if verbose_progress:
            print("    🎧 Loading and processing audio...")
        # Process audio
        audios = [padded_audio] if padded_audio is not None else []

        if verbose_progress:
            print("    🔧 Preparing model inputs...")
        # Prepare inputs
        inputs = processor(text=text, audio=audios, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = inputs.to(model.device).to(model.dtype)

        if verbose_progress:
            print("    🧠 Generating response...")
        # Generate response
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=20, do_sample=False)

        if verbose_progress:
            print("    📤 Decoding output...")
        # Decode output
        output = output[:, inputs.input_ids.shape[1]:]
        response = processor.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        # Print the raw model generated response
        print(f"Model Response: {response}")
        result = response.strip()

        # Remove generation-time hooks before computing fresh attention sweeps
        if vsv_applied and collect_attention:
            remove_vsv_layers(model, which_stack="decoder")
            vsv_applied = False

        if collect_attention:
            try:
                attention_entry = analyze_attention_change(
                    audio_path=audio_path,
                    prompt=prompt_text,
                    raw_audio=raw_audio,
                    padded_audio=padded_audio,
                    vsv=vsv if vsv_enabled else None,
                    vsv_lambda=vsv_lambda,
                    vsv_beta=vsv_beta,
                )
                if attention_entry is not None:
                    attention_entry.update({
                        "entry_id": entry_id,
                        "audio_filename": os.path.basename(audio_path),
                    })
            except Exception as e:
                attention_entry = None
                if verbose_progress:
                    print(f"    ⚠️ Attention analysis failed: {e}")

        return result, attention_entry

    except Exception as e:
        error_msg = f"Error processing {audio_path}: {e}"
        if verbose_progress:
            print(f"    ❌ {error_msg}")
        else:
            print(error_msg)
        return "", attention_entry

    finally:
        # Always remove VSV hooks after inference to prevent interference
        if vsv_applied:
            remove_vsv_layers(model, which_stack="decoder")
            if verbose_progress:
                print("    🔄 Vector steering hooks removed")


def load_mmau_dataset(file_path):
    """Load MMAU dataset from JSON file (audio ids + metadata)."""
    print(f"📂 Loading MMAU dataset from: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    # Load JSON file
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"📊 Loaded {len(data)} samples")

    # Convert to standardized format for compatibility
    standardized_data = []
    for item in data:
        standardized_data.append({
            'entry_id': item['id'],
            'audio_id': item['audio_id'],  # relative path like "./test-mini-audios/filename.wav"
            'dataset': item['dataset'],
            'task': item['task'],
            'split': item['split'],
            'category': item['category'],
            'sub_category': item['sub-category'],
            'difficulty': item['difficulty']
        })

    return standardized_data

def main(args):
    global verbose_progress, vsv_enabled, vsv_lambda, vsv_beta
    verbose_progress = args.verbose
    vsv_enabled = args.enable_vsv
    vsv_lambda = args.vsv_lambda
    vsv_beta = args.vsv_beta
    collect_attention = bool(args.attention_output)

    print(f"🎯 Vector steering {'ENABLED' if vsv_enabled else 'DISABLED'}")
    if vsv_enabled:
        print(f"   λ (steering strength): {vsv_lambda}")
        print(f"   β (layer multiplier): {vsv_beta}")
        print(f"   ℹ️  Steering vectors are NOT stored")
        print(f"   💡 Use MMAU_Qwen_inf_collection.py to collect vectors")
    if collect_attention:
        print(f"   🧠 Attention window analysis enabled -> {args.attention_output}")

    # Load and prepare MMAU dataset
    print("📊 Loading MMAU dataset...")
    dataset_samples = load_mmau_dataset(args.dataset_file)

    # Shuffle and limit dataset
    print("🔀 Randomly shuffling dataset...")
    random.shuffle(dataset_samples)

    if hasattr(args, 'max_samples') and args.max_samples and args.max_samples < len(dataset_samples):
        dataset_samples = dataset_samples[:args.max_samples]
        print(f"🔢 Limited to {args.max_samples} samples for testing")

    total_samples = len(dataset_samples)
    print(f"📝 Dataset prepared: {total_samples} samples to process")


    initialize_model()

    # Run inference
    evaluation_results = []
    attention_records = []

    print(f"🎯 Starting inference on {total_samples} samples...")
    start_time = time.time()

    for idx, sample in enumerate(tqdm(dataset_samples, desc="Processing samples", unit="sample")):
        # Extract sample data (MMAU format)
        entry_id = sample["entry_id"]
        audio_id = sample["audio_id"]

        # Convert relative audio path to absolute path
        # audio_id is like "./test-mini-audios/filename.wav"
        audio_filename = os.path.basename(audio_id)
        audio_path = os.path.join(args.audio_root_dir, audio_filename)

        prompt_text = PROMPT_TEXT
        dataset_name = sample["dataset"]
        task = sample["task"]
        split = sample["split"]
        category = sample["category"]
        sub_category = sample["sub_category"]
        difficulty = sample["difficulty"]

        # Check if audio file exists
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found: {audio_path}")
            continue

        # Inference model and get response with verbose flag
        response, attention_entry = inference(
            audio_path=audio_path,
            prompt=prompt_text,
            entry_id=entry_id,
            collect_attention=collect_attention
        )

        if collect_attention and attention_entry:
            attention_entry.update({
                "prompt": prompt_text,
                "task": task,
                "split": split,
                "category": category,
                "sub_category": sub_category,
            })
            attention_records.append(attention_entry)

        # Record evaluation result (MMAU format)
        evaluation_result = [entry_id, audio_filename, prompt_text, response,
                           dataset_name, task, split, category, sub_category, difficulty,
                           vsv_enabled, vsv_lambda, vsv_beta]
        evaluation_results.append(evaluation_result)

        # Progress reporting
        if (idx + 1) % 50 == 0 or (idx + 1) == total_samples:
            elapsed_time = time.time() - start_time
            avg_time_per_sample = elapsed_time / (idx + 1)
            estimated_total_time = avg_time_per_sample * total_samples
            remaining_time = max(0.0, estimated_total_time - elapsed_time)

            print(f"  📈 Progress: {idx + 1}/{total_samples} | "
                  f"Avg time/sample: {avg_time_per_sample:.1f}s | ETA: {remaining_time/60:.1f}m")

    total_time = time.time() - start_time
    processed_samples = len(evaluation_results)
    avg_time_per_sample = (total_time / processed_samples) if processed_samples else 0.0

    print(f"\n🏁 Inference completed!")
    print(f"  ✅ Processed samples: {processed_samples}/{total_samples}")
    print(f"  ⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"  ⚡ Average time per sample: {avg_time_per_sample:.1f}s")

    # Save attention window analysis if requested
    if collect_attention and attention_records:
        attention_payload = {
            "records": attention_records,
            "vsv_enabled": vsv_enabled,
            "vsv_lambda": vsv_lambda,
            "vsv_beta": vsv_beta,
            "dataset_file": args.dataset_file,
            "audio_root_dir": args.audio_root_dir,
            "total_samples": total_samples,
            "processed_samples": len(evaluation_results),
        }
        try:
            with open(args.attention_output, "w", encoding="utf-8") as f:
                json.dump(attention_payload, f, indent=2)
            print(f"\n🧠 Attention chunk analysis saved to {args.attention_output}")
        except Exception as e:
            print(f"\n❌ Error saving attention analysis: {e}")
    elif collect_attention and not attention_records:
        print("\n⚠️ Attention analysis enabled but no records were generated.")

    # Prepare output filename
    output_path = args.output_path
    if vsv_enabled:
        name_parts = output_path.rsplit('.', 1)
        if len(name_parts) == 2:
            output_path = f"{name_parts[0]}_lambda{vsv_lambda}.{name_parts[1]}"
        else:
            output_path = f"{output_path}_lambda{vsv_lambda}"

    # Save results
    print(f"💾 Saving results to {output_path}...")
    try:
        with open(output_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(["entry_id", "audio_filename", "prompt", "response",
                           "dataset", "task", "split", "category", "sub_category", "difficulty",
                           "vsv_enabled", "vsv_lambda", "vsv_beta"])
            writer.writerows(evaluation_results)
        print(f"✅ Results saved to {output_path}")
    except Exception as e:
        print(f"❌ Error saving results: {e}")

    print(f"\n🎉 MMAU inference completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MMAU audio understanding evaluation with vector steering (no vector storage)")

    # Dataset options (MMAU specific)
    parser.add_argument("--dataset_file", type=str,
                       default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
                       help="Path to MMAU dataset JSON file")
    parser.add_argument("--audio_root_dir", type=str,
                       default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
                       help="Root directory containing MMAU audio files")
    parser.add_argument("--output_path", type=str,
                       default="mmau_evaluation_result.csv",
                       help="Output path for CSV results file")
    parser.add_argument("--attention_output", type=str,
                       default="attention_chunk_results_noise.json",
                       help="Path to save attention window analysis JSON (set empty to disable)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose progress output for individual inference steps")

    # Vector steering options
    parser.add_argument("--enable_vsv", action="store_true",
                       help="Enable vector steering for audio hallucination mitigation")
    parser.add_argument("--vsv_lambda", type=float, default=0.05,
                       help="Vector steering strength (lambda). Higher values = stronger steering. Default: 0.05")
    parser.add_argument("--vsv_beta", type=float, default=0.0,
                       help="Layer-specific steering multiplier (beta). Layers 22-29: (1+3β), others: (1-β). Default: 0.0")

    # Testing options
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to process (for testing)")

    args = parser.parse_args()

    main(args)
