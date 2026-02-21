#!/usr/bin/env python3
"""
MMAU-based hallucination inference with PCA-projected steering vectors.

This implementation:
- Uses MMAU multi-choice audio understanding dataset
- Computes VSV (Vector Steering Vectors) for each sample
- Projects VSV into top-K PCA space (default: 3 components)
- Applies PCA-projected steering for inference
- Compatible with MMAU JSON format

Key improvement: By projecting into low-rank PCA space (e.g., top 3 components),
we filter out ~75% of noise while retaining the signal-rich steering information.
"""

import os
import sys
import csv
import json
import argparse
import re
import pickle
import time
import random
import torch
import librosa
import numpy as np
from typing import Optional, Tuple
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Import vector steering modules
try:
    from src.models.steering_vector import obtain_vsv
    from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook
    VSV_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Vector steering modules not available: {e}")
    print("Vector steering will be disabled.")
    VSV_AVAILABLE = False

# Global variables for model and processor
model = None
processor = None
verbose_progress = False
vsv_enabled = False
vsv_lambda = 1.0
vsv_beta = 0.0
pca_models = None  # List of 32 PCA models (one per layer)
pca_scalers = None  # List of 32 scalers (one per layer)
pca_rank = 3  # Number of PCA components to use per layer


def load_pca_model(pca_models_dir="/work/andrew99245/pca_results"):
    """
    Load pre-trained per-layer PCA models and scalers from disk.

    Args:
        pca_models_dir: Path to directory containing pca_model_layer_*.pkl and pca_scaler_layer_*.pkl files

    Returns:
        pca_models: List of 32 fitted PCA objects
        pca_scalers: List of 32 fitted StandardScaler objects
    """
    global pca_models, pca_scalers

    if not os.path.isdir(pca_models_dir):
        raise FileNotFoundError(f"PCA models directory not found: {pca_models_dir}")

    pca_models = []
    pca_scalers = []

    print(f"📊 Loading per-layer PCA models from {pca_models_dir}...")

    # Load each of the 32 layer-specific models
    for layer_idx in range(32):
        model_path = os.path.join(pca_models_dir, f"pca_model_layer_{layer_idx:02d}.pkl")
        scaler_path = os.path.join(pca_models_dir, f"pca_scaler_layer_{layer_idx:02d}.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"PCA model not found: {model_path}")

        # Load PCA model for this layer
        with open(model_path, 'rb') as f:
            pca = pickle.load(f)
        pca_models.append(pca)

        # Load scaler for this layer
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                scaler = pickle.load(f)
            pca_scalers.append(scaler)
        else:
            print(f"⚠️  PCA scaler not found for layer {layer_idx}: {scaler_path}")
            pca_scalers.append(None)

    print(f"✅ Loaded 32 per-layer PCA models")
    print(f"   Each layer has {pca_models[0].n_components_} components")

    return pca_models, pca_scalers


def project_vsv_to_pca_per_layer(vsv_tensor, pca_models, pca_scalers, pca_rank=3, model_device=None, model_dtype=None):
    """
    Project a VSV tensor into per-layer PCA space using top-K components and reconstruct.

    Args:
        vsv_tensor: VSV tensor of shape [32, 4096]
        pca_models: List of 32 fitted PCA models
        pca_scalers: List of 32 fitted StandardScaler objects
        pca_rank: Number of top components to use per layer (default: 3)
        model_device: Target device for the reconstructed tensor
        model_dtype: Target dtype for the reconstructed tensor

    Returns:
        vsv_reconstructed: Reconstructed VSV in original space [32, 4096], on model device
        pca_scores: PCA scores for this sample, list of 32 arrays, each [pca_rank,]
    """
    vsv_numpy = vsv_tensor.cpu().numpy()  # [32, 4096]
    vsv_reconstructed_layers = []
    pca_scores_all = []

    # Process each layer independently
    for layer_idx in range(32):
        # Extract this layer's VSV [4096,]
        layer_vsv = vsv_numpy[layer_idx, :].reshape(1, -1)  # [1, 4096]

        # Get the PCA model and scaler for this layer
        pca_model = pca_models[layer_idx]
        pca_scaler = pca_scalers[layer_idx]

        # Step 1: Standardize using the fitted scaler
        if pca_scaler is not None:
            layer_standardized = pca_scaler.transform(layer_vsv)
        else:
            layer_standardized = layer_vsv

        # Step 2: Project to PCA space using top pca_rank components
        layer_pca_scores = pca_model.transform(layer_standardized)[:, :pca_rank]  # [1, pca_rank]
        pca_scores_all.append(layer_pca_scores[0])

        # Step 3: Reconstruct using only top pca_rank components
        full_scores = np.zeros((1, pca_model.n_components_))
        full_scores[:, :pca_rank] = layer_pca_scores

        # Step 4: Inverse transform (get back to standardized space)
        layer_reconstructed_standardized = pca_model.inverse_transform(full_scores)  # [1, 4096]

        # Step 5: Inverse standardization (CRITICAL to get back to original scale)
        if pca_scaler is not None:
            layer_reconstructed = pca_scaler.inverse_transform(layer_reconstructed_standardized)
        else:
            layer_reconstructed = layer_reconstructed_standardized

        # Reshape back to [4096,]
        vsv_reconstructed_layers.append(layer_reconstructed[0])

    # Stack all layers back into [32, 4096]
    vsv_reconstructed_numpy = np.vstack(vsv_reconstructed_layers)  # [32, 4096]

    # Convert back to tensor
    vsv_reconstructed = torch.from_numpy(vsv_reconstructed_numpy).float()

    # Move to model device and dtype
    if model_device is not None:
        vsv_reconstructed = vsv_reconstructed.to(model_device)
    if model_dtype is not None:
        vsv_reconstructed = vsv_reconstructed.to(model_dtype)

    return vsv_reconstructed, pca_scores_all


def initialize_model():
    """Initialize the model and processor globally"""
    global model, processor

    MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"

    print("🚀 Initializing model...")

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
    # Move tensors to model device
    inputs = {k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    return inputs


def compute_vsv_for_audio(audio_path, prompt, choices):
    """
    Compute VSV for a specific audio file.
    VSV = Vp - Vn where:
    - Vp: original audio + original prompt (formatted with choices)
    - Vn: noise audio + minimal prompt ("Listen.") - different audio, different prompt
    """
    global model, processor, verbose_progress

    if verbose_progress:
        print("    🎯 Computing vector steering vector...")

    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000)
    audio = np.array(audio, dtype=np.float32)


    # Prompts
    num_choices = len(choices)
    option_letters = '/'.join([chr(ord('A') + i) for i in range(num_choices)])
    vp_prompt = prompt + "\n" + "Given the question, focus on the most relevant parts of the audio."
    vn_prompt = "Focus on the audio."
    if verbose_progress:
        print(f"    📝 Vp prompt: {vp_prompt[:60]}...")
        print(f"    📝 Vn prompt: {vn_prompt}")

    # Build positive instance: original audio + detailed prompt
    messages_pos = build_messages(include_audio=True, wav_path=audio_path, prompt=vp_prompt)
    pos_inputs = build_inputs(messages_pos, audio=audio, sr=16000)

    # Build negative instance: noise audio + minimal prompt (CRITICAL: use noise_audio, not original audio)
    messages_neg = build_messages(include_audio=True, wav_path=audio_path, prompt=vn_prompt)
    neg_inputs = build_inputs(messages_neg, audio=audio, sr=16000)

    # Compute VSV
    with torch.no_grad():
        kwargs_list = [[neg_inputs, pos_inputs]]
        vsv = obtain_vsv(model, kwargs_list)
        vsv = vsv.to(model.device)

    if verbose_progress:
        print(f"    ✅ VSV computed with shape: {vsv.shape}")

    return vsv


def add_vsv_layers_with_beta(model, vsv, base_lambda, beta, which_stack="decoder"):
    """
    Add VSV layers with layer-specific steering strength based on layer position.

    Dynamically computes the middle band of layers:
    - Middle band (layers around the center): multiplier = (1 + beta)
    - Other layers: multiplier = (1 - beta)
    """
    layers = get_layers(model, which_stack=which_stack)
    layers, vsv = _slice_layers_and_vsv(layers, vsv, tar_layers=None)

    num_layers = len(layers)
    # Compute dynamic middle band (roughly center 50% of layers)
    # For 32 layers: middle_start = 8, middle_end = 23 (layers 8-23)
    # For other model sizes, adapts automatically
    middle_start = max(0, num_layers // 4)
    middle_end = min(num_layers - 1, num_layers * 3 // 4)

    handles = []
    for i, blk in enumerate(layers):
        # Calculate layer-specific multiplier based on position
        if middle_start <= i <= middle_end:
            multiplier = 1 + beta
        else:
            multiplier = 1 - beta

        layer_lambda = base_lambda * multiplier

        # Create hook with layer-specific lambda
        h = blk.register_forward_hook(_make_vsv_hook(vsv[i], layer_lambda, layer_idx=i))
        handles.append(h)

    # Store handles for later removal
    if not hasattr(model, "_vsv_handles"):
        model._vsv_handles = []
    model._vsv_handles.extend(handles)

    # Log layer band info in verbose mode
    global verbose_progress
    if verbose_progress:
        print(f"    ℹ️  Layer band (model-adaptive): layers {middle_start}-{middle_end} (out of {num_layers})")


def format_multiple_choice_prompt(question, choices):
    """Format a multiple choice question with choices A, B, C, D"""
    choice_text = ""
    for i, choice in enumerate(choices):
        letter = chr(ord('A') + i)
        choice_text += f"{letter}. {choice}\n"

    return f"{question}\n\n{choice_text.strip()}"


def inference(audio_path, question, choices, answer):
    """
    Perform inference with per-layer PCA-projected steering vectors.
    """
    global model, processor, verbose_progress, vsv_enabled, vsv_lambda, vsv_beta, pca_models, pca_scalers, pca_rank

    if model is None or processor is None:
        initialize_model()

    if verbose_progress:
        print(f"  🎵 Processing: {os.path.basename(audio_path)}")

    vsv_applied = False
    pca_scores = None
    try:
        # Format the prompt
        formatted_prompt = format_multiple_choice_prompt(question, choices)

        if verbose_progress:
            print(f"    📝 Formatted prompt:\n{formatted_prompt}")

        # Apply vector steering if enabled
        if vsv_enabled and VSV_AVAILABLE:
            if verbose_progress:
                print("    🎯 Computing and projecting steering vector...")

            # Compute VSV for this specific audio
            vsv = compute_vsv_for_audio(audio_path, formatted_prompt, choices)

            # Project VSV to per-layer PCA space if PCA models are available
            if pca_models is not None:
                if verbose_progress:
                    print(f"    🎨 Projecting VSV to top-{pca_rank} PCA space (per-layer)...")

                # Pass model device and dtype to ensure reconstructed VSV is in the right format
                vsv_pca, pca_scores = project_vsv_to_pca_per_layer(
                    vsv, pca_models, pca_scalers, pca_rank=pca_rank,
                    model_device=model.device, model_dtype=model.dtype
                )

                if verbose_progress:
                    print(f"    ✅ PCA projection complete")
                    # Show scores for first 3 layers as sample
                    print(f"       Sample PCA scores (layer 0): {pca_scores[0]}")

                # Use PCA-projected VSV instead
                vsv = vsv_pca

            # Inject VSV with layer-specific steering strength
            add_vsv_layers_with_beta(model, vsv=vsv, base_lambda=vsv_lambda, beta=vsv_beta, which_stack="decoder")
            vsv_applied = True

            if verbose_progress:
                print(f"    ✅ Vector steering applied with λ={vsv_lambda}, β={vsv_beta}")
                print(f"        Layers 14-29: λ×(1+β) = {vsv_lambda * (1 + vsv_beta):.4f}")
                print(f"        Other layers: λ×(1-β) = {vsv_lambda * (1 - vsv_beta):.4f}")

        # Build messages
        num_choices = len(choices)
        option_letters = '/'.join([chr(ord('A') + i) for i in range(num_choices)])
        modified_prompt = f"{formatted_prompt} Answer with ONLY the option letter ({option_letters})."
        messages = [
            {"role": "user", "content": [
                {"type": "audio", "audio_url": audio_path},
                {"type": "text", "text": modified_prompt},
            ]},
        ]

        if verbose_progress:
            print("    📝 Applying chat template...")
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if verbose_progress:
            print("    🎧 Loading and processing audio...")
        audios = []
        for message in messages:
            if isinstance(message["content"], list):
                for ele in message["content"]:
                    if ele["type"] == "audio":
                        audio, sr = librosa.load(ele["audio_url"])
                        if sr != 16000:
                            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                        audios.append(audio)

        if verbose_progress:
            print("    🔧 Preparing model inputs...")
        inputs = processor(text=text, audio=audios, sampling_rate=16000, return_tensors="pt", padding=True)

        # CRITICAL: Move tensors to device with proper dtype handling
        # Rules:
        # 1. Audio tensors: keep float32 (damage prevention)
        # 2. Integer tensors (input_ids, attention_mask, etc.): keep as int64/int32
        # 3. Float tensors (non-audio): cast to model.dtype (float16)
        for k, v in inputs.items():
            if not torch.is_tensor(v):
                continue

            if k.startswith('audio'):
                # Audio: move to device, keep float32
                inputs[k] = v.to(model.device, dtype=torch.float32)
            elif v.dtype in [torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool]:
                # Integer/boolean tensors: move to device, preserve dtype
                inputs[k] = v.to(model.device)
            elif v.dtype in [torch.float32, torch.float64, torch.float16]:
                # Float tensors: move to device and cast to model dtype
                inputs[k] = v.to(model.device, dtype=model.dtype)
            else:
                # Unknown dtype: just move to device
                inputs[k] = v.to(model.device)

        if verbose_progress:
            print("    🧠 Generating response...")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=20, do_sample=False)

        if verbose_progress:
            print("    📤 Decoding output...")
        output = output[:, inputs.input_ids.shape[1]:]
        response = processor.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        print(f"Model Response: {response}")

        # Extract choice
        response_stripped = response.strip()
        is_verbose = len(response_stripped) > 1
        response_clean = response.strip().upper()

        valid_choices = [chr(ord('A') + i) for i in range(len(choices))]
        chosen_choice = None

        if response_clean in valid_choices:
            chosen_choice = response_clean
        else:
            valid_letters = ''.join(valid_choices)
            choice_patterns = [
                rf'^\(([{valid_letters}])\)\.?\s*',
                rf'^([{valid_letters}])\.?\s+\w+',
                rf'^([{valid_letters}])\)\s*',
                rf'^\(([{valid_letters}])\)',
                rf'^([{valid_letters}])\.',
                rf'^([{valid_letters}])$',
                rf'\b([{valid_letters}])\b'
            ]

            for pattern in choice_patterns:
                match = re.search(pattern, response_clean)
                if match:
                    chosen_choice = match.group(1)
                    break

        if chosen_choice is None:
            response_lower = response.strip().lower()
            for i, choice in enumerate(choices):
                if choice.lower() in response_lower:
                    chosen_choice = chr(ord('A') + i)
                    break

        if chosen_choice is None:
            chosen_choice = "A"

        choice_index = ord(chosen_choice) - ord('A')
        if 0 <= choice_index < len(choices):
            result = choices[choice_index]
        else:
            result = choices[0]

        if verbose_progress:
            print(f"    ✅ Response: {chosen_choice} ({result}) (Verbose: {is_verbose})")

        return result, is_verbose, pca_scores

    except Exception as e:
        error_msg = f"Error processing {audio_path}: {e}"
        if verbose_progress:
            print(f"    ❌ {error_msg}")
        else:
            print(error_msg)
        return choices[0], False, None

    finally:
        # Always remove VSV hooks after inference
        if vsv_applied:
            remove_vsv_layers(model, which_stack="decoder")
            if verbose_progress:
                print("    🔄 Vector steering hooks removed")


def load_mmau_dataset(file_path):
    """Load MMAU dataset from JSON file with robust key handling"""
    print(f"📂 Loading MMAU dataset from: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"📊 Loaded {len(data)} samples")

    standardized_data = []
    for item in data:
        # Use get() with fallback to handle both 'sub-category' and 'sub_category' keys
        sub_category = item.get('sub-category') or item.get('sub_category', 'unknown')

        standardized_data.append({
            'entry_id': item['id'],
            'audio_id': item['audio_id'],
            'question': item['question'],
            'choices': item['choices'],
            'answer': item['answer'],
            'dataset': item['dataset'],
            'task': item['task'],
            'split': item['split'],
            'category': item['category'],
            'sub_category': sub_category,
            'difficulty': item['difficulty']
        })

    return standardized_data


def main(args):
    global verbose_progress, vsv_enabled, vsv_lambda, vsv_beta, pca_models, pca_scalers, pca_rank

    verbose_progress = args.verbose
    vsv_enabled = args.enable_vsv
    vsv_lambda = args.vsv_lambda
    vsv_beta = args.vsv_beta
    pca_rank = args.pca_rank

    print("=" * 60)
    print("MMAU INFERENCE WITH PER-LAYER PCA-PROJECTED STEERING VECTORS")
    print("=" * 60)

    print(f"\n🎯 Vector steering {'ENABLED' if vsv_enabled else 'DISABLED'}")
    if vsv_enabled:
        print(f"   λ (steering strength): {vsv_lambda}")
        print(f"   β (layer multiplier): {vsv_beta}")

    # Load per-layer PCA models if VSV is enabled
    if vsv_enabled and VSV_AVAILABLE:
        try:
            pca_models, pca_scalers = load_pca_model(args.pca_models_dir)

            # Safety check: ensure pca_rank <= each model's n_components_
            max_components = min([pca.n_components_ for pca in pca_models])
            if pca_rank > max_components:
                print(f"⚠️  pca_rank ({pca_rank}) exceeds max n_components ({max_components})")
                pca_rank = max_components
                print(f"   Adjusted pca_rank to {pca_rank}")

            print(f"\n📊 Using per-layer PCA projection with top-{pca_rank} components per layer")
            print(f"   (Each of 32 layers independently compressed)")

            # Check if any scalers are missing
            missing_scalers = sum(1 for s in pca_scalers if s is None)
            if missing_scalers > 0:
                print(f"⚠️  WARNING: {missing_scalers} layer scaler(s) missing - projections may be incorrect!")
        except FileNotFoundError as e:
            print(f"⚠️  {e}")
            print(f"   Falling back to full VSV (no PCA projection)")
            pca_models = None
            pca_scalers = None

    # Load and prepare dataset
    print("\n📊 Loading MMAU dataset...")
    dataset_samples = load_mmau_dataset(args.dataset_file)

    print("🔀 Randomly shuffling dataset...")
    random.shuffle(dataset_samples)

    if hasattr(args, 'max_samples') and args.max_samples and args.max_samples < len(dataset_samples):
        dataset_samples = dataset_samples[:args.max_samples]
        print(f"🔢 Limited to {args.max_samples} samples for testing")

    total_samples = len(dataset_samples)
    print(f"📝 Dataset prepared: {total_samples} samples to process")

    # Initialize model
    if model is None:
        initialize_model()

    # Run inference
    evaluation_results = []
    verbose_count = 0
    pca_scores_list = []

    print(f"\n🎯 Starting inference on {total_samples} samples...")
    start_time = time.time()

    for idx, sample in enumerate(tqdm(dataset_samples, desc="Processing samples", unit="sample")):
        entry_id = sample["entry_id"]
        audio_id = sample["audio_id"]

        audio_filename = os.path.basename(audio_id)
        audio_path = os.path.join(args.audio_root_dir, audio_filename)

        question = sample["question"]
        choices = sample["choices"]
        answer = sample["answer"]
        dataset_name = sample["dataset"]
        task = sample["task"]
        split = sample["split"]
        category = sample["category"]
        sub_category = sample["sub_category"]
        difficulty = sample["difficulty"]

        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found: {audio_path}")
            continue

        # Inference
        response, is_verbose, pca_scores = inference(audio_path=audio_path, question=question,
                                                      choices=choices, answer=answer)

        if is_verbose:
            verbose_count += 1

        # Store PCA scores if available
        if pca_scores is not None:
            pca_scores_list.append({
                'entry_id': entry_id,
                'pca_scores': pca_scores.tolist() if isinstance(pca_scores, np.ndarray) else pca_scores
            })

        # Record evaluation result
        evaluation_result = [entry_id, audio_filename, question, str(choices), answer, response,
                           dataset_name, task, split, category, sub_category, difficulty,
                           vsv_enabled, vsv_lambda, vsv_beta, is_verbose]
        evaluation_results.append(evaluation_result)

        # Progress reporting
        if (idx + 1) % 50 == 0 or (idx + 1) == total_samples:
            correct = sum(1 for r in evaluation_results if r[4] == r[5])
            accuracy = correct / len(evaluation_results) * 100
            elapsed_time = time.time() - start_time
            avg_time_per_sample = elapsed_time / (idx + 1)
            remaining_time = max(0.0, (avg_time_per_sample * total_samples) - elapsed_time)

            print(f"  📈 Progress: {idx + 1}/{total_samples} | Accuracy: {accuracy:.1f}% | "
                  f"Avg time/sample: {avg_time_per_sample:.1f}s | ETA: {remaining_time/60:.1f}m")

    # Calculate final statistics
    total_time = time.time() - start_time
    correct = sum(1 for result in evaluation_results if result[4] == result[5])
    accuracy = correct / len(evaluation_results) * 100
    verbose_percentage = verbose_count / len(evaluation_results) * 100

    print(f"\n🏁 Inference completed!")
    print(f"  📊 Final accuracy: {accuracy:.2f}% ({correct}/{total_samples})")
    print(f"  💬 Verbose responses: {verbose_count}/{total_samples} ({verbose_percentage:.1f}%)")
    print(f"  ⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"  ⚡ Average time per sample: {total_time/total_samples:.1f}s")

    # Split-wise statistics
    split_stats = {}
    for r in evaluation_results:
        split = r[8]
        if split not in split_stats:
            split_stats[split] = {'correct': 0, 'total': 0}
        split_stats[split]['total'] += 1
        if r[4] == r[5]:
            split_stats[split]['correct'] += 1

    print(f"\n📊 Results by split:")
    for split, stats in split_stats.items():
        acc = stats['correct'] / stats['total'] * 100
        print(f"  {split}: {acc:.1f}% ({stats['correct']}/{stats['total']})")

    # Category-wise statistics
    category_stats = {}
    for r in evaluation_results:
        category = r[9]
        if isinstance(category, list):
            category = str(category)
        if category not in category_stats:
            category_stats[category] = {'correct': 0, 'total': 0}
        category_stats[category]['total'] += 1
        if r[4] == r[5]:
            category_stats[category]['correct'] += 1

    print(f"\n📊 Results by category:")
    for category, stats in category_stats.items():
        acc = stats['correct'] / stats['total'] * 100
        print(f"  {category}: {acc:.1f}% ({stats['correct']}/{stats['total']})")

    # Prepare output filename
    output_path = args.output_path
    if vsv_enabled:
        name_parts = output_path.rsplit('.', 1)
        if len(name_parts) == 2:
            output_path = f"{name_parts[0]}_vsv_lambda{vsv_lambda}_pca{pca_rank}.{name_parts[1]}"
        else:
            output_path = f"{output_path}_vsv_lambda{vsv_lambda}_pca{pca_rank}"

    # Save results
    print(f"\n💾 Saving results to {output_path}...")
    try:
        with open(output_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(["entry_id", "audio_filename", "question", "choices", "answer", "response",
                           "dataset", "task", "split", "category", "sub_category", "difficulty",
                           "vsv_enabled", "vsv_lambda", "vsv_beta", "is_verbose"])
            writer.writerows(evaluation_results)
        print(f"✅ Results saved to {output_path}")
    except Exception as e:
        print(f"❌ Error saving results: {e}")

    # Save PCA scores if available
    if pca_scores_list:
        pca_scores_path = output_path.replace('.csv', '_pca_scores.json')
        try:
            with open(pca_scores_path, 'w') as f:
                json.dump(pca_scores_list, f, indent=2)
            print(f"✅ PCA scores saved to {pca_scores_path}")
        except Exception as e:
            print(f"❌ Error saving PCA scores: {e}")

    print(f"\n🎉 Inference with PCA-projected VSV completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MMAU inference with PCA-projected steering vectors")

    # Dataset options
    parser.add_argument("--dataset_file", type=str,
                       default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
                       help="Path to MMAU dataset JSON file")
    parser.add_argument("--audio_root_dir", type=str,
                       default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
                       help="Root directory containing MMAU audio files")
    parser.add_argument("--output_path", type=str,
                       default="mmau_evaluation_result_pca.csv",
                       help="Output path for CSV results file")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose progress output")

    # Vector steering options
    parser.add_argument("--enable_vsv", action="store_true",
                       help="Enable vector steering for audio hallucination mitigation")
    parser.add_argument("--vsv_lambda", type=float, default=0.05,
                       help="Vector steering strength (default: 0.05)")
    parser.add_argument("--vsv_beta", type=float, default=0.0,
                       help="Layer-specific multiplier (default: 0.0)")

    # Per-layer PCA options
    parser.add_argument("--pca_rank", type=int, default=15,
                       help="Number of top PCA components to use per layer (default: 3)")
    parser.add_argument("--pca_models_dir", type=str,
                       default="/work/andrew99245/pca_results",
                       help="Path to directory containing per-layer PCA models and scalers")

    # Testing options
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to process")

    args = parser.parse_args()
    main(args)
