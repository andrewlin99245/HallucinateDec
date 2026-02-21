import os
import sys
import csv
import argparse
import torch
import librosa
import time
import random
import numpy as np
import json
from typing import Optional, Tuple, Dict
import torch.nn.functional as F
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Global variables
model = None
processor = None
verbose_progress = False

MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
DEFAULT_DATASET_FILE = os.path.join("understanding_sound_data", "metadata", "balanced_merged_test_2871.txt")
DEFAULT_AUDIO_ROOT = os.path.join("understanding_sound_data", "audio")

# ----------------------------
# Initialization
# ----------------------------
def initialize_model():
    """Initialize the model and processor globally"""
    global model, processor

    print("🚀 Initializing Qwen2-Audio-7B-Instruct...")

    print("  📦 Loading configuration...")
    config = Qwen2AudioConfig.from_pretrained(MODEL_PATH)

    print("  🤖 Loading model (this may take a few minutes)...")
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        config=config,
        dtype=torch.float16,
        device_map="auto",
    ).eval()

    print("  🔧 Loading processor...")
    processor = AutoProcessor.from_pretrained(MODEL_PATH)

    print("✅ Model initialization complete!")


# ----------------------------
# Audio utilities
# ----------------------------
def build_inputs_from_audio_array(audio_array, prompt, sr=16000):
    """Build model inputs from audio array instead of file path"""
    global processor, model

    # Build messages with dummy audio_url to generate chat template with <|AUDIO|> token
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": "dummy.wav"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    # Apply chat template (this will insert <|AUDIO|> token)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Process with audio array
    inputs = processor(
        text=text,
        audio=[audio_array],
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )

    # Move tensors to model device
    inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    return inputs


# ----------------------------
# Vector computation
# ----------------------------
@torch.no_grad()
def compute_hidden_state_vector(audio_array, prompt, sr=16000):
    """
    Compute hidden state vector V for given audio array and prompt.
    Returns: tensor of shape [num_layers, hidden_dim]
    """
    vsv_prompt = f"Focus on the given audio and answer the following question. {prompt} Answer just yes or no."

    # Build inputs from audio array
    inputs = build_inputs_from_audio_array(audio_array, vsv_prompt, sr=sr)

    # Forward pass with hidden states
    outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    hidden_states = outputs.hidden_states

    # Extract last token's hidden state from each layer
    layer_vectors = []
    for layer_idx in range(1, len(hidden_states)):  # Skip embedding layer
        last_token_hidden = hidden_states[layer_idx][0, -1, :]
        layer_vectors.append(last_token_hidden)

    # Stack into [num_layers, hidden_dim]
    V = torch.stack(layer_vectors, dim=0)

    return V


def compute_four_vectors_with_listen(audio_array, prompt, sr=16000):
    """
    Compute V_p, V_n, V_listen, and V_broke for given audio and prompt.

    Args:
        audio_array: numpy array with audio samples
        prompt: text prompt (task-specific question)
        sr: sampling rate for the audio

    Returns:
        V_p: hidden state vector for positive instance (real audio + task prompt)
        V_n: hidden state vector for negative instance (silent audio + task prompt)
        V_listen: hidden state vector for minimally-biased audio (real audio + "Listen.")
        V_broke: hidden state vector for low-pass filtered audio + "Listen."
    """
    # Ensure audio is float32 numpy array (processor expects list of arrays)
    audio = np.asarray(audio_array, dtype=np.float32)

    # Create silent audio
    soundless_audio = np.zeros_like(audio)

    # Compute V_p (positive: real audio + task prompt)
    if verbose_progress:
        print("    Computing V_p (real audio + task prompt)...")
    V_p = compute_hidden_state_vector(audio, prompt, sr=sr)

    # Compute V_n (negative: silent audio + task prompt)
    if verbose_progress:
        print("    Computing V_n (silent audio + task prompt)...")
    V_n = compute_hidden_state_vector(soundless_audio, prompt, sr=sr)

    # Compute V_listen (real audio + minimal prompt "Listen.")
    if verbose_progress:
        print("    Computing V_listen (real audio + 'Listen.')...")
    V_listen = compute_hidden_state_vector(audio, "Listen.", sr=sr)

    # Compute V_broke (strongly low-pass filtered audio + "Listen.")
    if verbose_progress:
        print("    Computing V_broke (strong low-pass filtered audio + 'Listen.')...")
    filtered_audio = apply_strong_lowpass(audio, sr)
    V_broke = compute_hidden_state_vector(filtered_audio, "Listen.", sr=sr)

    if verbose_progress:
        print(f"    ✅ Vectors computed with shape: {tuple(V_p.shape)}")

    return V_p, V_n, V_listen, V_broke


def compute_pairwise_cosine_similarities(vectors: Dict[str, torch.Tensor]) -> Dict[str, list]:
    """
    Compute pairwise cosine similarities between all provided vectors.

    Args:
        vectors: mapping from vector name to tensor of shape [num_layers, hidden_dim]

    Returns:
        cosine_similarities: dict mapping "name1|name2" -> [num_layers] cosine similarity values
    """
    names = list(vectors.keys())
    if not names:
        return {}

    normalized = {name: F.normalize(vec, p=2, dim=1) for name, vec in vectors.items()}
    cosine_similarities: Dict[str, list] = {}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            name_i = names[i]
            name_j = names[j]
            cos_vals = torch.sum(normalized[name_i] * normalized[name_j], dim=1)
            cosine_similarities[f"{name_i}|{name_j}"] = cos_vals.cpu().numpy().tolist()

    return cosine_similarities


def run_inference(audio_array, prompt, sr=16000, audio_reference="dummy.wav"):
    """
    Run inference to get model prediction.

    Args:
        audio_array: numpy array with audio samples
        prompt: text prompt
        sr: sampling rate for the audio
        audio_reference: optional path/identifier for logging

    Returns:
        response: 'Yes' or 'No'
    """
    global model, processor

    if verbose_progress:
        print("    Running inference for prediction...")

    # Prepare audio
    audio = np.asarray(audio_array, dtype=np.float32)

    # Build messages
    modified_prompt = f"Focus on the given audio and answer the following question. {prompt} Answer just yes or no."
    messages = [
        {"role": "user", "content": [
            {"type": "audio", "audio_url": audio_reference or "dummy.wav"},
            {"type": "text", "text": modified_prompt},
        ]},
    ]

    # Apply chat template
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Process audio
    audios = []
    for message in messages:
        if isinstance(message["content"], list):
            for ele in message["content"]:
                if ele["type"] == "audio":
                    audios.append(audio)

    # Prepare inputs
    inputs = processor(text=text, audio=audios, sampling_rate=sr, return_tensors="pt", padding=True)
    inputs = inputs.to(model.device).to(model.dtype)

    # Generate
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=10)

    # Decode
    input_len = inputs["input_ids"].shape[-1]
    gen = output[0][input_len:]
    response_text = processor.tokenizer.decode(gen, skip_special_tokens=True)

    # Normalize to Yes/No
    resp_l = response_text.strip().lower()
    if "yes" in resp_l:
        response = "Yes"
    elif "no" in resp_l:
        response = "No"
    else:
        response = "No"  # Default

    if verbose_progress:
        print(f"    Model response: {response}")

    return response


# ----------------------------
# Local dataset helper
# ----------------------------
def load_local_dataset(file_path):
    """Load dataset from local TSV file"""
    print(f"📂 Loading local dataset from: {file_path}")

    with open(file_path, 'r') as f:
        lines = f.readlines()

    data_lines = [line.strip() for line in lines if not line.startswith('#') and line.strip()]
    header = data_lines[0].split('\t')

    data = []
    for line in data_lines[1:]:
        if line:
            fields = line.split('\t')
            if len(fields) >= 6:
                data.append({
                    'entry_id': fields[0],
                    'audio_index': fields[1],
                    'prompt_text': fields[2],
                    'object': fields[3],
                    'attribute': fields[4],
                    'label': fields[5],
                    'sampling': fields[6] if len(fields) > 6 else 'unknown'
                })

    print(f"📊 Loaded {len(data)} samples")
    return data


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to mono by averaging channels."""
    if audio.ndim == 1:
        return audio
    # Average across channels (axis 0 if (channels, samples), else last axis)
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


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


def load_audio_from_sample(sample, audio_root: Optional[str], target_sr: int = 16000) -> Tuple[np.ndarray, int, Optional[str]]:
    """
    Resolve and load audio data for a dataset sample.

    Returns:
        audio_array: numpy array (mono) at target_sr
        sampling_rate: int (should equal target_sr)
        source_path: optional string path where audio was loaded from
    Raises:
        FileNotFoundError if no audio data could be located.
    """
    attempted_paths = []

    # 1. Direct audio array (HuggingFace Audio feature)
    audio_field = sample.get("audio")
    if audio_field is not None:
        array = None
        sr = target_sr
        source_path = None

        if isinstance(audio_field, dict):
            if audio_field.get("array") is not None:
                array = np.asarray(audio_field["array"], dtype=np.float32)
                sr = audio_field.get("sampling_rate") or audio_field.get("sampling_rate_hz") or sr
                source_path = audio_field.get("path")
            elif audio_field.get("bytes") is not None:
                # Some datasets store raw bytes; librosa can decode via soundfile
                import io
                import soundfile as sf
                buffer = io.BytesIO(audio_field["bytes"])
                array, sr = sf.read(buffer)
        elif isinstance(audio_field, (list, np.ndarray)):
            array = np.asarray(audio_field, dtype=np.float32)

        if array is not None:
            array = _ensure_mono(array)
            if sr != target_sr:
                array = librosa.resample(array, orig_sr=sr, target_sr=target_sr)
                sr = target_sr
            return array, sr, source_path

    # 2. Potential path hints from sample metadata
    candidate_keys = [
        "audio_path",
        "audio_filepath",
        "audio_file",
        "file_path",
        "path",
        "audio_url",
    ]

    candidate_paths = []
    for key in candidate_keys:
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            candidate_paths.append(value.strip())

    # 3. Derive filename from audio_index (common for AudioCaps)
    audio_index = sample.get("audio_index")
    if isinstance(audio_index, str) and audio_index.strip():
        stem = audio_index.strip()
        candidate_paths.extend([
            stem,
            f"{stem}.wav",
            f"{stem}.mp3",
            f"{stem}.flac",
        ])

    # 4. Resolve candidates relative to audio_root
    resolved_candidates = []
    for candidate in candidate_paths:
        paths_to_try = []
        if os.path.isabs(candidate):
            paths_to_try.append(candidate)
        else:
            if audio_root:
                paths_to_try.append(os.path.join(audio_root, candidate))
            paths_to_try.append(candidate)

        for path in paths_to_try:
            normalized_path = os.path.normpath(path)
            if normalized_path not in resolved_candidates:
                resolved_candidates.append(normalized_path)

    # 5. Attempt to load from resolved paths
    for path in resolved_candidates:
        attempted_paths.append(path)
        if os.path.exists(path):
            audio, sr = librosa.load(path, sr=target_sr)
            audio = _ensure_mono(np.asarray(audio, dtype=np.float32))
            return audio, sr, path

    attempted_str = "\n    ".join(attempted_paths) if attempted_paths else "    <no candidate paths generated>"
    raise FileNotFoundError(
        f"Could not locate audio for sample (entry_id={sample.get('entry_id')}, audio_index={audio_index}). "
        f"Tried:\n    {attempted_str}"
    )


# ----------------------------
# Main processing loop
# ----------------------------
def main(args):
    global verbose_progress
    verbose_progress = args.verbose

    dataset_file = (args.dataset_file or "").strip()
    audio_root = (args.audio_root or "").strip()
    if not audio_root:
        audio_root = None
    args.audio_root = audio_root

    # Load dataset
    if dataset_file:
        if not os.path.exists(dataset_file):
            print(f"⚠️  Local dataset file not found at {dataset_file}. Falling back to HuggingFace dataset.")
            dataset_file = ""
        else:
            args.dataset_file = dataset_file

    if dataset_file:
        print("📊 Loading local dataset...")
        dataset_samples = load_local_dataset(dataset_file)

        print("🔀 Randomly shuffling dataset...")
        random.shuffle(dataset_samples)

        if hasattr(args, 'max_samples') and args.max_samples and args.max_samples < len(dataset_samples):
            dataset_samples = dataset_samples[:args.max_samples]
            print(f"🔢 Limited to {args.max_samples} samples for testing")

        total_samples = len(dataset_samples)
        use_local_dataset = True
    else:
        print("📊 Loading HuggingFace dataset...")
        dataset = load_dataset(args.dataset_name)
        dataset_samples = list(dataset['test'])

        print("🔀 Randomly shuffling dataset...")
        random.shuffle(dataset_samples)

        total_samples = len(dataset_samples)
        use_local_dataset = False
        print(f"📝 Dataset loaded: {total_samples} samples to process")

    # Initialize model
    if model is None:
        initialize_model()

    print(f"🎯 Starting vector comparison on {total_samples} samples...")
    print(f"🎧 Using V_listen with prompt: 'Listen.'")
    start_time = time.time()

    results = []
    skipped_samples = 0

    for idx, sample in enumerate(tqdm(dataset_samples, desc="Processing samples", unit="sample")):
        entry_id = sample.get("entry_id", f"sample_{idx}")
        audio_index = sample.get("audio_index", f"unknown_{idx}")
        prompt_text = sample.get("prompt_text", "")
        label = sample.get("label", "No")

        try:
            audio_array, sr, audio_source = load_audio_from_sample(sample, args.audio_root, target_sr=16000)
        except FileNotFoundError as err:
            skipped_samples += 1
            print(f"  ⚠️ Skipping sample {entry_id} ({audio_index}): {err}")
            continue

        # Compute four vectors
        V_p, V_n, V_listen, V_broke = compute_four_vectors_with_listen(audio_array, prompt_text, sr=sr)

        # Compute pairwise cosine similarities
        cosine_sims = compute_pairwise_cosine_similarities({
            'V_p': V_p,
            'V_n': V_n,
            'V_listen': V_listen,
            'V_broke': V_broke,
        })

        # Run inference to get model prediction
        response = run_inference(audio_array, prompt_text, sr=sr, audio_reference=audio_source or f"{audio_index}.wav")

        # Store result
        result = {
            'audio_index': audio_index,
            'entry_id': entry_id,
            'prompt': prompt_text,
            'label': label,
            'response': response,
            'cosine_pairs': cosine_sims,
            'audio_source': audio_source,
        }
        results.append(result)

        # Progress logging
        if (idx + 1) % 10 == 0 or (idx + 1) == total_samples:
            elapsed_time = time.time() - start_time
            processed = max(len(results), 1)
            avg_time_per_sample = elapsed_time / processed
            estimated_total_time = avg_time_per_sample * max(total_samples - skipped_samples, 1)
            remaining_time = max(0.0, estimated_total_time - elapsed_time)

            print(f"  📈 Progress: {idx + 1}/{total_samples} | "
                  f"Processed: {len(results)} | Avg time/sample: {avg_time_per_sample:.1f}s | ETA: {remaining_time/60:.1f}m")

    total_time = time.time() - start_time

    print(f"\n🏁 Processing completed!")
    print(f"  ⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"  ⚡ Average time per sample: {total_time/total_samples:.1f}s")

    # Calculate accuracy
    correct_count = sum(1 for r in results if r['response'] == r['label'])
    accuracy = correct_count / len(results) * 100
    print(f"  🎯 Accuracy: {accuracy:.2f}% ({correct_count}/{len(results)})")

    # Save results to JSON
    output_path = args.output_path
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    print(f"💾 Saving results to {output_path}...")

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"✅ Results saved to {output_path}")

    # Print summary statistics
    print(f"\n📊 Summary Statistics:")
    print(f"  Total samples processed: {len(results)}")

    # Calculate average cosine similarities across all samples and layers
    if results:
        sample_pairs = results[0].get('cosine_pairs', {})
        if sample_pairs:
            first_pair_values = next(iter(sample_pairs.values()))
            num_layers = len(first_pair_values)
            print(f"  Number of layers: {num_layers}")

            pair_names = list(sample_pairs.keys())
            sums = {pair: [0.0] * num_layers for pair in pair_names}
            counts = {pair: 0 for pair in pair_names}

            for result in results:
                for pair in pair_names:
                    values = result['cosine_pairs'].get(pair)
                    if values is None:
                        continue
                    counts[pair] += 1
                    for layer_idx in range(min(num_layers, len(values))):
                        sums[pair][layer_idx] += values[layer_idx]

            averages = {}
            for pair in pair_names:
                if counts[pair] > 0:
                    averages[pair] = [value / counts[pair] for value in sums[pair]]
                else:
                    averages[pair] = [float('nan')] * num_layers

            # Print overall averages
            print(f"\n  Average cosine similarities (across all layers):")
            for pair in pair_names:
                mean_val = np.nanmean(averages[pair])
                print(f"    cos({pair}): {mean_val:.4f} (from {counts[pair]} samples)")

            # Layer-wise summary
            print(f"\n  Layer-wise average cosine similarities:")
            header_cells = [f"cos({pair})" for pair in pair_names]
            print(f"    Layer | " + " | ".join(header_cells))
            separator_cells = ["-" * len(cell) for cell in header_cells]
            print(f"    ------| " + " | ".join(separator_cells))
            for layer_idx in range(num_layers):
                layer_vals = " | ".join(f"{averages[pair][layer_idx]:11.4f}" for pair in pair_names)
                print(f"    {layer_idx:5d} | {layer_vals}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare V_p, V_n, V_listen, and V_broke vectors (Qwen2-Audio-7B-Instruct)")

    # Dataset options
    parser.add_argument("--dataset_name", type=str, help="Hugging face dataset name.", default="kuanhuggingface/AudioHallucination_AudioCaps-Random-v2")
    parser.add_argument("--dataset_file", type=str, help="Path to local dataset TSV file", default=DEFAULT_DATASET_FILE)
    parser.add_argument("--audio_root", type=str, help="Directory containing local audio files", default=DEFAULT_AUDIO_ROOT)
    parser.add_argument("--output_path", type=str, help="Output path of JSON file.", default=os.path.join("results", "qwen_vector_comparison_listen_results.json"))
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose progress output")

    # Testing options
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to process (for testing)")

    args = parser.parse_args()
    main(args)
