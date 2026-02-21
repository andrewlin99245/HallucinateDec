#!/usr/bin/env python3
"""
Animal/Language sound attention analysis with composed 3-clip audio.
Gemma3n-E4B-it version, adapted from Animal_Qwen_inf_composed_focus.py.

For each trial:
  1. Randomly pick 3 clips from 3 different labels (animal or language, p=0.5 each)
  2. Concatenate them sequentially (clip1 + noise + clip2 + noise + clip3)
  3. For each of the 3 labels, compute VSV with vp_prompt = "Focus on the sound of {label}."
     and find the best attention window of the same token length as that clip
  4. Compute overlap between the selected window and the true position of that clip
  5. Report average overlap percentage across all trials and all 3 queries per trial

Dataset: /work/andrew99245/audios/sdata/Animal/
  - metadata.csv with columns: file, attribute_label, ...
  - audio/ directory with wav files
Language dataset: /work/andrew99245/audios/sdata/Language/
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
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
from transformers import Gemma3nForConditionalGeneration, Gemma3nProcessor

# Import Gemma-specific vector steering modules
from src.models.steering_vector_gemma_adaptive import obtain_vsv
from src.layers.gemma_llm_layer_adaptive import add_vsv_layers_adaptive, remove_vsv_layers

# Audio token IDs for Gemma3n
AUDIO_START_TOKEN_ID = 262272  # single start-of-audio marker
AUDIO_TOKEN_ID = 262273        # soft audio token (repeated N times for the audio content)

VN_PROMPT = "Focus on the entire audio."
INFERENCE_PROMPT = "Focus on the audio."  # used only for the position-extraction pass
INFERENCE_TEMPLATE = "Focus on the audio."
GENERIC_VP_PROMPT = "Focus on the entire audio."
GAP_SAMPLES = 16000  # 1 s gap between clips at 16 kHz

MODEL_ID = "google/gemma-3n-E4B-it"

# Global variables for model and processor
model = None
processor = None


def initialize_model():
    """Initialize the Gemma3n model and processor globally."""
    global model, processor

    print("Initializing Gemma3n model...")

    model = Gemma3nForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",  # required for output_attentions=True
    ).eval()

    processor = Gemma3nProcessor.from_pretrained(MODEL_ID)

    print("Model initialization complete!")


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to mono by averaging channels."""
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def load_raw_audio(audio_path: str) -> np.ndarray:
    """Load mono 16k audio as a flat numpy array."""
    audio, _ = librosa.load(audio_path, sr=16000)
    print(len(audio))
    return _ensure_mono(np.array(audio, dtype=np.float32))


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    """Return boolean mask for audio tokens in the input sequence."""
    return (input_ids == AUDIO_TOKEN_ID).cpu().numpy()


def precompute_col_sums(attn_dict: Dict[str, torch.Tensor], audio_positions: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Precompute per-layer column sums of text-to-audio attention for efficient window scoring.
    Only sums over text query positions (non-audio tokens), eliminating causal bias from
    audio-to-audio self-attention.
    """
    seq_len = next(iter(attn_dict.values())).shape[-1]
    text_mask = np.ones(seq_len, dtype=bool)
    text_mask[audio_positions] = False
    text_positions = np.where(text_mask)[0]

    col_sums = {}
    for layer_name, attn in attn_dict.items():
        attn_avg = attn.mean(dim=0).mean(dim=0).cpu().numpy()  # (seq_len, seq_len)
        col_sums[layer_name] = attn_avg[text_positions, :].sum(axis=0)
    return col_sums


def find_best_window_sized(audio_positions: np.ndarray, base_cols: Dict[str, np.ndarray],
                           focus_cols: Dict[str, np.ndarray],
                           window_size: int) -> Tuple[int, int, float, Dict[str, float]]:
    """
    Slide a window of a given token size over audio positions and find the one
    with the maximum mean proportion ratio (focus / base) across layers.
    """
    if len(audio_positions) == 0 or window_size <= 0:
        return 0, 0, 0.0, {}

    window_size = min(window_size, len(audio_positions))
    layer_names = list(base_cols.keys())

    base_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in base_cols.items()}
    focus_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in focus_cols.items()}

    best_gain = -1e9
    best_start = 0
    best_layer_gain: Dict[str, float] = {}
    gain_list = []
    for start in range(0, len(audio_positions) - window_size + 1):
        end = start + window_size
        window_idx = audio_positions[start:end]

        base_props = []
        focus_props = []
        layer_gain = {}

        for ln in layer_names:
            b_total = base_total_audio.get(ln, 0.0)
            f_total = focus_total_audio.get(ln, 0.0)
            b_win = float(base_cols[ln][window_idx].sum())
            f_win = float(focus_cols[ln][window_idx].sum())
            b_prop = b_win / b_total if b_total > 0 else 0.0
            f_prop = f_win / f_total if f_total > 0 else 0.0
            base_props.append(b_prop)
            focus_props.append(f_prop)
            layer_gain[ln] = f_prop - b_prop

        if not base_props:
            continue

        gain = float(np.mean(np.array(focus_props) / (np.array(base_props) + 1e-9)))
        gain_list.append(gain)
        if gain > best_gain:
            best_gain = gain
            best_start = start
            best_layer_gain = layer_gain
    print(gain)
    best_end = best_start + window_size
    print(best_start / len(audio_positions), best_end / len(audio_positions))
    if best_gain == -1e9:
        best_gain = 0.0
    return best_start, best_end, best_gain, best_layer_gain


def find_best_window_sized_debug(audio_positions: np.ndarray, base_cols: Dict[str, np.ndarray],
                                  focus_cols: Dict[str, np.ndarray],
                                  window_size: int, label: str = "") -> Tuple[int, int, float, Dict[str, float]]:
    """Debug version: prints gain at each window position."""
    if len(audio_positions) == 0 or window_size <= 0:
        return 0, 0, 0.0, {}

    window_size = min(window_size, len(audio_positions))
    layer_names = list(base_cols.keys())

    base_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in base_cols.items()}
    focus_total_audio = {ln: float(cols[audio_positions].sum()) for ln, cols in focus_cols.items()}

    best_gain = -1e9
    best_start = 0
    best_layer_gain: Dict[str, float] = {}
    gains_by_position = []
    for start in range(0, len(audio_positions) - window_size + 1):
        end = start + window_size
        window_idx = audio_positions[start:end]

        base_props = []
        focus_props = []
        layer_gain = {}

        for ln in layer_names:
            b_total = base_total_audio.get(ln, 0.0)
            f_total = focus_total_audio.get(ln, 0.0)
            b_win = float(base_cols[ln][window_idx].sum())
            f_win = float(focus_cols[ln][window_idx].sum())
            b_prop = b_win / b_total if b_total > 0 else 0.0
            f_prop = f_win / f_total if f_total > 0 else 0.0
            base_props.append(b_prop)
            focus_props.append(f_prop)
            layer_gain[ln] = f_prop - b_prop

        if not base_props:
            continue

        gain = float(np.mean(np.array(focus_props) / (np.array(base_props) + 1e-9)))
        gains_by_position.append(gain)
        if gain > best_gain:
            best_gain = gain
            best_start = start
            best_layer_gain = layer_gain

    if gains_by_position:
        total = len(audio_positions)
        step = max(1, (total - window_size) // 10)
        sampled = [(i, gains_by_position[i]) for i in range(0, len(gains_by_position), step)]
        print(f"  [{label}] gain range: {min(gains_by_position):.6f} to {max(gains_by_position):.6f} "
              f"| best_start={best_start}/{total} | sampled gains: {[(i, f'{g:.5f}') for i, g in sampled]}")

    best_end = best_start + window_size
    if best_gain == -1e9:
        best_gain = 0.0
    return best_start, best_end, best_gain, best_layer_gain


def compute_overlap_percentage(target_start: int, target_len: int,
                               window_start: int, window_end: int,
                               total_tokens: int) -> Dict[str, float]:
    """Compute overlap stats between selected window and the target clip segment."""
    if target_len <= 0 or total_tokens <= 0:
        return {
            "overlap_tokens": 0,
            "target_token_count": int(target_len),
            "window_token_count": max(0, window_end - window_start),
            "target_start_index": int(target_start),
            "window_start_index": int(window_start),
            "window_end_index": int(window_end),
            "overlap_pct": 0.0,
        }

    target_end = target_start + target_len
    overlap_len = max(0, min(window_end, target_end) - max(window_start, target_start))
    overlap_pct = (overlap_len / target_len * 100) if target_len > 0 else 0.0
    return {
        "overlap_tokens": overlap_len,
        "target_token_count": target_len,
        "window_token_count": window_end - window_start,
        "target_start_index": int(target_start),
        "window_start_index": int(window_start),
        "window_end_index": int(window_end),
        "overlap_pct": overlap_pct,
    }


def build_messages_gemma(audio_array: Optional[np.ndarray], prompt: str) -> list:
    """Build Gemma3n-style chat messages with optional audio."""
    if audio_array is not None:
        content = [
            {"type": "audio", "audio": audio_array},
            {"type": "text", "text": prompt},
        ]
    else:
        content = [{"type": "text", "text": prompt}]
    return [{"role": "user", "content": content}]


def encode_messages_gemma(messages: list) -> Dict:
    """
    Encode chat messages for Gemma3n using apply_chat_template with tokenize=True.
    Handles dtype safely: integer tensors (input_ids, attention_mask) stay as int,
    float tensors are moved to model dtype.
    """
    global processor, model
    enc = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    result = {}
    for k, v in enc.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                result[k] = v.to(model.device).to(model.dtype)
            else:
                result[k] = v.to(model.device)
        else:
            result[k] = v
    return result


def compute_vsv_for_audio(audio_path: str, vp_prompt: str,
                          audio_override: Optional[np.ndarray] = None,
                          vn_prompt: str = VN_PROMPT) -> torch.Tensor:
    """
    Compute VSV using contrast pair:
    VSV = hidden_state(audio + vp_prompt) - hidden_state(audio + vn_prompt)
    """
    global model

    if audio_override is not None:
        audio = np.asarray(audio_override, dtype=np.float32)
    else:
        audio, _ = librosa.load(audio_path, sr=16000)
        audio = _ensure_mono(np.array(audio, dtype=np.float32))

    messages_pos = build_messages_gemma(audio, vp_prompt)
    messages_neg = build_messages_gemma(audio, vn_prompt)

    pos_inputs = encode_messages_gemma(messages_pos)
    neg_inputs = encode_messages_gemma(messages_neg)

    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list, extract_all_channels=False).to(model.device)

    return vsv


def run_forward_with_attn(audio_path: str, prompt: str, audio_array: np.ndarray,
                          apply_vsv: bool = False, vsv: Optional[torch.Tensor] = None,
                          vsv_lambda: float = 0.05, vsv_beta: float = 0.0) -> Tuple[Dict[str, torch.Tensor], np.ndarray]:
    """Run a forward pass with optional VSV and return attentions plus audio mask.

    Handles Gemma3n's audio expansion: a single placeholder token (262272) in
    input_ids is expanded to many audio feature embeddings during the forward
    pass, so the attention matrix seq_len > len(input_ids).  We detect this and
    build the audio mask in attention-space by comparing with a text-only input.
    """
    global model

    messages = build_messages_gemma(audio_array, prompt)
    inputs = encode_messages_gemma(messages)

    applied = False
    if apply_vsv and vsv is not None:
        add_vsv_layers_adaptive(model, vsv=vsv, lam=vsv_lambda, beta=vsv_beta, which_stack="decoder")
        applied = True

    with torch.no_grad():
        output = model(**inputs, output_attentions=True)

    if applied:
        remove_vsv_layers(model, which_stack="decoder")

    attn_dict = {}
    if hasattr(output, "attentions") and output.attentions is not None:
        for layer_idx, attn in enumerate(output.attentions):
            if attn is not None:
                attn_dict[f"layer_{layer_idx}"] = attn.detach().float().cpu()

    # --- Determine audio token positions in attention space ---
    input_len = inputs["input_ids"].shape[-1]
    if attn_dict:
        attn_seq_len = next(iter(attn_dict.values())).shape[-1]
    else:
        attn_seq_len = input_len

    if attn_seq_len == input_len:
        # No expansion: audio tokens are directly represented in input_ids
        audio_mask = identify_audio_tokens(inputs["input_ids"])
    else:
        # Gemma3n expanded audio placeholder(s) into many feature embeddings.
        # Build a text-only reference to find how many text tokens there are
        # and where the audio region starts.
        text_messages = build_messages_gemma(None, prompt)
        text_inputs = encode_messages_gemma(text_messages)
        text_input_len = text_inputs["input_ids"].shape[-1]

        ids_a = inputs["input_ids"][0].cpu().numpy()
        ids_t = text_inputs["input_ids"][0].cpu().numpy()

        # Find where the two id sequences first diverge (= audio insertion point)
        diverge = min(input_len, text_input_len)
        for j in range(min(input_len, text_input_len)):
            if ids_a[j] != ids_t[j]:
                diverge = j
                break

        n_audio_tokens = attn_seq_len - text_input_len
        audio_mask = np.zeros((1, attn_seq_len), dtype=bool)
        if n_audio_tokens > 0:
            audio_mask[0, diverge:diverge + n_audio_tokens] = True
        print(f"  [audio expansion] input_ids={input_len}, attn_seq={attn_seq_len}, "
              f"audio_tokens={n_audio_tokens}, insert@{diverge}")

    return attn_dict, audio_mask


def estimate_clip_token_boundaries(clip_starts: List[int], clip_lengths: List[int],
                                    total_samples: int, total_audio_tokens: int) -> List[Tuple[int, int]]:
    """
    Estimate token-space start and length for each clip given its sample-space start offset
    and length, the total composed audio length in samples, and the total audio token count.
    Returns list of (start_token_idx, token_length) for each clip.
    """
    boundaries = []
    for start, length in zip(clip_starts, clip_lengths):
        start_token = round(start / total_samples * total_audio_tokens)
        end_token = round((start + length) / total_samples * total_audio_tokens)
        boundaries.append((start_token, end_token - start_token))
    return boundaries


def analyze_composed_audio(audio_path: str, composed_audio: np.ndarray,
                           labels: List[str], domains: List[str],
                           clip_starts: List[int], clip_lengths: List[int],
                           total_samples: int,
                           vsv_lambda: float, vsv_beta: float,
                           debug: bool = False) -> List[Dict]:
    """
    For each clip in the composed audio, compute VSV and find the best attention window.
    vp_prompt depends on domain:
      - animal:   "Focus on the sound of {label}."
      - language: "Focus on the {label} speaking."
    """
    results = []

    # ── Per-trial setup (once, label-independent) ──────────────────────────────
    # Lightweight pass to extract audio_positions and clip_boundaries only
    _, audio_mask = run_forward_with_attn(
        audio_path, INFERENCE_PROMPT, composed_audio,
        apply_vsv=False, vsv=None, vsv_lambda=vsv_lambda, vsv_beta=vsv_beta
    )
    audio_positions = np.where(audio_mask[0])[0]
    total_audio_tokens = len(audio_positions)
    clip_boundaries = estimate_clip_token_boundaries(clip_starts, clip_lengths, total_samples, total_audio_tokens)

    # ── Per-label loop ─────────────────────────────────────────────────────────
    for i, (label, domain) in enumerate(zip(labels, domains)):
        if domain == "language":
            vp_prompt = f"Focus on the {label} speaking."
        else:
            vp_prompt = f"Focus on the {label}."
        inference_prompt = INFERENCE_TEMPLATE
        print(vp_prompt)

        # Unsteered base with inference prompt → base_cols
        attn_base, _ = run_forward_with_attn(
            audio_path, inference_prompt, composed_audio,
            apply_vsv=False, vsv=None, vsv_lambda=vsv_lambda, vsv_beta=vsv_beta
        )
        attn_base = {k: v for k, v in attn_base.items() if 22 <= int(k.split("_")[1]) <= 33}
        base_cols = precompute_col_sums(attn_base, audio_positions)

        # Label-specific VSV and steered pass → focus_label_cols
        vsv_label = compute_vsv_for_audio(audio_path, vp_prompt, audio_override=composed_audio)
        attn_focus_label, _ = run_forward_with_attn(
            audio_path, inference_prompt, composed_audio,
            apply_vsv=True, vsv=vsv_label, vsv_lambda=vsv_lambda, vsv_beta=vsv_beta
        )
        attn_focus_label = {k: v for k, v in attn_focus_label.items() if 22 <= int(k.split("_")[1]) <= 33}
        focus_label_cols = precompute_col_sums(attn_focus_label, audio_positions)

        clip_start, clip_token_len = clip_boundaries[i]
        window_size = max(1, clip_token_len)

        if debug:
            start_idx, end_idx, best_gain, layer_gain = find_best_window_sized_debug(
                audio_positions, base_cols, focus_label_cols, window_size, label=label
            )
        else:
            start_idx, end_idx, best_gain, layer_gain = find_best_window_sized(
                audio_positions, base_cols, focus_label_cols, window_size
            )

        overlap_stats = compute_overlap_percentage(
            clip_start, clip_token_len, start_idx, end_idx, total_audio_tokens
        )
        print(i, overlap_stats["overlap_pct"])
        results.append({
            "clip_index": i,
            "label": label,
            "vp_prompt": vp_prompt,
            "clip_token_start": clip_start,
            "clip_token_len": clip_token_len,
            "window_start": start_idx,
            "window_end": end_idx,
            "window_size": window_size,
            "total_audio_tokens": total_audio_tokens,
            "mean_gain": best_gain,
            "overlap": overlap_stats,
            "overlap_pct": overlap_stats["overlap_pct"],
        })

    return results


def load_animal_dataset(metadata_path: str, audio_dir: str):
    """Load Animal or Language dataset from metadata CSV."""
    print(f"Loading dataset from: {metadata_path}")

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


def generate_composed_trials(animal_samples: List[Dict], language_samples: List[Dict],
                             num_trials: int) -> List[List[Dict]]:
    """
    Generate composed audio trials with 3 clips each.
    Each slot independently draws from animal (p=0.5) or language (p=0.5) pool.
    All 3 clips in a trial must have distinct labels.
    """
    by_label_animal: Dict[str, List[Dict]] = {}
    for s in animal_samples:
        by_label_animal.setdefault(s["label"], []).append(s)

    by_label_language: Dict[str, List[Dict]] = {}
    for s in language_samples:
        by_label_language.setdefault(s["label"], []).append(s)

    animal_labels = list(by_label_animal.keys())
    language_labels = list(by_label_language.keys())

    if len(animal_labels) + len(language_labels) < 3:
        raise ValueError("Need at least 3 distinct labels across both domains")

    trials = []
    for _ in range(num_trials):
        chosen_labels: set = set()
        trial = []
        attempts = 0
        while len(trial) < 3 and attempts < 1000:
            attempts += 1
            if random.random() < 0.5:
                pool, by_label = animal_labels, by_label_animal
            else:
                pool, by_label = language_labels, by_label_language
            if not pool:
                continue
            lbl = random.choice(pool)
            if lbl in chosen_labels:
                continue
            chosen_labels.add(lbl)
            trial.append(random.choice(by_label[lbl]))
        if len(trial) == 3:
            trials.append(trial)

    return trials


def main(args):
    vsv_lambda = args.vsv_lambda
    vsv_beta = args.vsv_beta
    num_trials = args.num_trials

    print(f"VSV lambda: {vsv_lambda}, beta: {vsv_beta}")
    print(f"Composing {num_trials} trials of 3 clips from different labels")
    print(f"vsv_pos_prompt = \"Focus on the sound of {{label}}.\" | inference_prompt = \"{INFERENCE_PROMPT}\"")

    def load_and_filter(metadata_path, audio_dir, target_labels, domain_tag):
        samples = load_animal_dataset(metadata_path, audio_dir)
        samples = [s for s in samples if os.path.exists(s["audio_path"])]
        samples = [s for s in samples
                   if abs(librosa.get_duration(path=s["audio_path"]) - 5.0) <= 0.05]
        samples = [s for s in samples if s["label"] in target_labels]
        for s in samples:
            s["domain"] = domain_tag
        print(f"[{domain_tag}] {len(samples)} clips from {sorted(target_labels)}")
        return samples

    TARGET_ANIMALS = {"dog", "cat", "rooster", "cow", "frog", "crow"}
    TARGET_LANGUAGES = {"English", "French", "Chinese", "Japanese"}

    animal_samples = load_and_filter(
        args.metadata_path, args.audio_dir, TARGET_ANIMALS, "animal")
    language_samples = load_and_filter(
        args.language_metadata_path, args.language_audio_dir, TARGET_LANGUAGES, "language")

    # Generate composed trials
    trials = generate_composed_trials(animal_samples, language_samples, num_trials)
    print(f"Generated {len(trials)} composed trials")

    initialize_model()

    records = []
    all_overlaps = []
    start_time = time.time()

    for idx, trial in enumerate(tqdm(trials, desc="Processing trials", unit="trial")):
        labels = [s["label"] for s in trial]
        domains = [s["domain"] for s in trial]
        filenames = [s["audio_filename"] for s in trial]

        try:
            # Load clips and interleave with 1 s energy-matched noise
            clip_audios = []
            clip_lengths = []
            clip_starts = []
            cumulative = 0
            for s in trial:
                raw = load_raw_audio(s["audio_path"])
                clip_starts.append(cumulative)
                clip_audios.append(raw)
                clip_lengths.append(len(raw))
                cumulative += len(raw) + GAP_SAMPLES  # advance past clip + gap

            # Normalize all clips to the same per-sample energy (average across clips)
            avg_energy = np.mean([np.mean(c ** 2) for c in clip_audios])
            clip_audios = [
                c * np.sqrt(avg_energy / (np.mean(c ** 2) + 1e-9))
                for c in clip_audios
            ]

            # Generate noise with the same per-sample energy as the normalized clips
            noise_raw = np.random.randn(GAP_SAMPLES).astype(np.float32)
            noise = noise_raw * np.sqrt(avg_energy / np.mean(noise_raw ** 2))

            segments = []
            for j, clip in enumerate(clip_audios):
                segments.append(clip)
                if j < len(clip_audios) - 1:
                    segments.append(noise)
            composed_audio = np.concatenate(segments).astype(np.float32)
            total_samples = len(composed_audio)

            # Use the first clip's path as a dummy path for message building
            dummy_audio_path = trial[0]["audio_path"]

            # Run analysis for each of the 3 labels
            clip_results = analyze_composed_audio(
                dummy_audio_path, composed_audio,
                labels, domains, clip_starts, clip_lengths, total_samples,
                vsv_lambda, vsv_beta,
                debug=args.debug,
            )

            trial_overlaps = [r["overlap_pct"] for r in clip_results]
            mean_overlap = float(np.mean(trial_overlaps))
            all_overlaps.extend(trial_overlaps)

            record = {
                "trial_index": idx,
                "filenames": filenames,
                "labels": labels,
                "clip_sample_lengths": clip_lengths,
                "mean_overlap_pct": mean_overlap,
                "clip_results": clip_results,
            }
            records.append(record)

        except Exception as e:
            print(f"Error processing trial {idx} ({filenames}): {e}")
            continue

        if (idx + 1) % 50 == 0 or (idx + 1) == num_trials:
            elapsed = time.time() - start_time
            avg = elapsed / (idx + 1)
            remaining = max(0.0, avg * num_trials - elapsed)
            mean_so_far = np.mean(all_overlaps) if all_overlaps else 0.0

            print(f"  Progress: {idx + 1}/{num_trials} | "
                  f"Mean overlap: {mean_so_far:.1f}% | "
                  f"Avg: {avg:.1f}s/trial | ETA: {remaining/60:.1f}m")

    total_time = time.time() - start_time

    # ========== Summary statistics ==========
    if not records:
        print("No records produced.")
        return

    trial_mean_overlaps = [r["mean_overlap_pct"] for r in records]

    print(f"\n{'='*60}")
    print(f"RESULTS  ({len(records)} trials, {total_time/60:.1f} min)")
    print(f"{'='*60}")
    print(f"  Overall mean overlap:  {np.mean(all_overlaps):6.2f}% +/- {np.std(all_overlaps):5.2f}%")
    print(f"  Per-trial mean overlap: {np.mean(trial_mean_overlaps):6.2f}% +/- {np.std(trial_mean_overlaps):5.2f}%")
    print(f"  Total clip queries:    {len(all_overlaps)}")

    # Per-label breakdown
    label_overlaps: Dict[str, List[float]] = {}
    for r in records:
        for cr in r["clip_results"]:
            lbl = cr["label"]
            if lbl not in label_overlaps:
                label_overlaps[lbl] = []
            label_overlaps[lbl].append(cr["overlap_pct"])

    print(f"\nPer-label breakdown:")
    print(f"  {'Label':<12} {'N':>4}  {'Overlap':>10}")
    for lbl in sorted(label_overlaps.keys()):
        overlaps = label_overlaps[lbl]
        print(f"  {lbl:<12} {len(overlaps):>4}  {np.mean(overlaps):>9.2f}%")

    # Per-position breakdown (clip 1, 2, 3)
    pos_overlaps: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    for r in records:
        for cr in r["clip_results"]:
            pos_overlaps[cr["clip_index"]].append(cr["overlap_pct"])

    print(f"\nPer-position breakdown:")
    for pos in [0, 1, 2]:
        overlaps = pos_overlaps[pos]
        print(f"  Clip {pos + 1}: {np.mean(overlaps):6.2f}% +/- {np.std(overlaps):5.2f}%  (n={len(overlaps)})")

    print(f"{'='*60}")

    # ========== Save results ==========
    output_payload = {
        "summary": {
            "num_trials": len(records),
            "vsv_lambda": vsv_lambda,
            "vsv_beta": vsv_beta,
            "vp_prompt_template": "Focus on the sound of {label}.",
            "overall_mean_overlap_pct": float(np.mean(all_overlaps)),
            "overall_std_overlap_pct": float(np.std(all_overlaps)),
            "per_trial_mean_overlap_pct": float(np.mean(trial_mean_overlaps)),
            "per_trial_std_overlap_pct": float(np.std(trial_mean_overlaps)),
            "total_clip_queries": len(all_overlaps),
        },
        "records": records,
    }

    try:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2)
        print(f"\nDetailed results saved to {args.output_json}")
    except Exception as e:
        print(f"\nError saving JSON results: {e}")

    # Save compact CSV (one row per clip query)
    try:
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["trial_index", "clip_index", "label", "filename",
                             "clip_token_start", "clip_token_len",
                             "window_start", "window_end",
                             "overlap_pct", "mean_gain"])
            for r in records:
                for ci, cr in enumerate(r["clip_results"]):
                    writer.writerow([
                        r["trial_index"], cr["clip_index"], cr["label"],
                        r["filenames"][ci],
                        cr["clip_token_start"], cr["clip_token_len"],
                        cr["window_start"], cr["window_end"],
                        cr["overlap_pct"], cr["mean_gain"],
                    ])
        print(f"CSV results saved to {args.output_csv}")
    except Exception as e:
        print(f"Error saving CSV results: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Composed 3-clip audio attention analysis with label-aware VSV (Gemma3n)"
    )

    parser.add_argument("--metadata_path", type=str,
                        default="/work/andrew99245/audios/sdata/Animal/metadata.csv",
                        help="Path to Animal metadata CSV")
    parser.add_argument("--audio_dir", type=str,
                        default="/work/andrew99245/audios/sdata/Animal/audio",
                        help="Directory containing Animal audio files")
    parser.add_argument("--language_metadata_path", type=str,
                        default="/work/andrew99245/audios/sdata/Language/metadata.csv",
                        help="Path to Language metadata CSV")
    parser.add_argument("--language_audio_dir", type=str,
                        default="/work/andrew99245/audios/sdata/Language/audio",
                        help="Directory containing Language audio files")
    parser.add_argument("--output_json", type=str,
                        default="animal_gemma_composed_focus.json",
                        help="Output path for detailed JSON results")
    parser.add_argument("--output_csv", type=str,
                        default="animal_gemma_composed_focus.csv",
                        help="Output path for compact CSV results")
    parser.add_argument("--vsv_lambda", type=float, default=0.075,
                        help="Vector steering strength (lambda). Default: 0.02")
    parser.add_argument("--vsv_beta", type=float, default=0.0,
                        help="Adaptive steering beta parameter. Default: 0.0")
    parser.add_argument("--num_trials", type=int, default=100,
                        help="Number of composed audio trials to generate. Default: 500")
    parser.add_argument("--debug", action="store_true",
                        help="Print per-window gain values for diagnosing VSV effectiveness")

    args = parser.parse_args()
    main(args)
