#!/usr/bin/env python3
"""
MMAU-based hallucination inference adapted from Clotho_Qwen_inf.py.
This implementation:
- Uses MMAU multi-choice audio understanding dataset
- Processes audio files from MMAU audio directory
- Compatible with MMAU JSON format (id, audio_id, question, choices, answer, dataset, task, split, category, sub-category, difficulty)
- Supports vector steering for audio hallucination mitigation
- Does NOT store steering vectors (use MMAU_Qwen_inf_collection.py for vector collection)
- Grid search functionality has been removed
"""

import os
import sys
import csv
import json
import argparse
import re
import torch
import librosa
import time
import random
import numpy as np
from typing import Optional, Tuple
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig


# Import vector steering modules
from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers, get_layers, _slice_layers_and_vsv, _make_vsv_hook

# Global variables for model and processor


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
    # Split the noise into two parts whose total duration equals the audio duration
    noise1_len = original_len 
    noise2_len = original_len - noise1_len
    noise1 = total_noise[:noise1_len]
    noise2 = total_noise[noise1_len:]
    return np.concatenate([noise1, audio, noise2]).astype(np.float32)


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
    Compute VSV as average of two contrast pairs:
    VSV = 0.5 * VSV1 + 0.5 * VSV2 where:
    - VSV1: (original audio + vp_prompt) - (original audio + vn_prompt)
    - VSV2: (original audio + prompt) - (silent audio + prompt)
    """
    global model, processor, verbose_progress

    if verbose_progress:
        print("    🎯 Computing averaged vector steering vector...")

    # Load audio and ensure mono
    audio, sr = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    audio = _add_noise_padding(audio)

    # Create silent audio
    silent_audio = np.zeros_like(audio)

    # Prompts for VSV computation
    vp_prompt = prompt + "\n" + "\n" + "Given the question, focus on the most relevant parts of the audio."
    #vp_prompt = "Focus on the meaningful parts of the audio"
    vn_prompt = "Focus on the audio."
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

def format_multiple_choice_prompt(question, choices):
    """Format a multiple choice question with choices A, B, C, D"""
    choice_text = ""
    for i, choice in enumerate(choices):
        letter = chr(ord('A') + i)  # Convert 0,1,2,3 to A,B,C,D
        choice_text += f"{letter}. {choice}\n"

    return f"{question}\n\n{choice_text.strip()}"

def build_prompt(question, choices):
    """Construct the generation prompt (matches attention_window_vsv formatting)."""
    question_text = question.strip()
    option_letters = [chr(ord("A") + i) for i in range(len(choices))]
    option_lines = [f"{letter}. {choice}" for letter, choice in zip(option_letters, choices)]
    options_block = "\n".join(option_lines)
    answer_instruction = f"Answer with ONLY the option letter ({'/'.join(option_letters)})."
    return f"{question_text}\n\n{options_block}\n\n{answer_instruction}"

def inference(audio_path, question, choices, answer, entry_id=None):
    """
    Perform inference on audio with the given question and multiple choices.
    Returns the chosen answer, whether the response was verbose.
    Supports vector steering if enabled.
    Note: Steering vectors are NOT stored (use MMAU_Qwen_inf_collection.py for that).
    """
    global model, processor, verbose_progress, vsv_enabled, vsv_lambda, vsv_beta

    if model is None or processor is None:
        initialize_model()

    if verbose_progress:
        print(f"  🎵 Processing: {os.path.basename(audio_path)}")

    vsv_applied = False
    try:
        # Format the prompt with multiple choices
        formatted_prompt = format_multiple_choice_prompt(question, choices)
        modified_prompt = build_prompt(question, choices)

        if verbose_progress:
            print(f"    📝 Formatted prompt:\n{formatted_prompt}")

        # Apply vector steering if enabled
        if vsv_enabled:
            if verbose_progress:
                print("    🎯 Applying vector steering...")

            # Compute VSV for this specific audio using the exact generation prompt
            vsv = compute_vsv_for_audio(audio_path, formatted_prompt, choices)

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
                {"type": "text", "text": modified_prompt},
            ]},
        ]
        #print(modified_prompt)
        if verbose_progress:
            print("    📝 Applying chat template...")
        # Apply chat template
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if verbose_progress:
            print("    🎧 Loading and processing audio...")
        # Process audio
        audios = []
        for message in messages:
            if isinstance(message["content"], list):
                for ele in message["content"]:
                    if ele["type"] == "audio":
                        audio, sr = librosa.load(ele["audio_url"])
                        if sr != 16000:
                            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                        audio = _ensure_mono(np.asarray(audio, dtype=np.float32))
                        audio = _add_noise_padding(audio)
                        audios.append(audio)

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

        # Check if response is verbose (should only be a single letter like "A", "B", "C", or "D")
        response_stripped = response.strip()
        is_verbose = len(response_stripped) > 1

        # Clean and normalize response to extract choice
        response_clean = response.strip().upper()

        # Extract choice from response (dynamically based on number of choices)
        valid_choices = [chr(ord('A') + i) for i in range(len(choices))]
        chosen_choice = None

        # First try: exact single letter match
        if response_clean in valid_choices:
            chosen_choice = response_clean
        else:
            # Create robust regex patterns to handle various formats
            valid_letters = ''.join(valid_choices)  # e.g., "ABCD" or "AB" or "ABCDE"
            choice_patterns = [
                rf'^\(([{valid_letters}])\)\.?\s*',     # (A). or (A) followed by anything
                rf'^([{valid_letters}])\.?\s+\w+',      # A. man or A man
                rf'^([{valid_letters}])\)\s*',          # A) followed by anything
                rf'^\(([{valid_letters}])\)',           # (A) in parentheses
                rf'^([{valid_letters}])\.',             # A. with period
                rf'^([{valid_letters}])$',              # Exact single letter
                rf'\b([{valid_letters}])\b'             # Letter as standalone word (fallback)
            ]

            for pattern in choice_patterns:
                match = re.search(pattern, response_clean)
                if match:
                    chosen_choice = match.group(1)
                    break

        # If no clear choice found, try to match with actual choice text
        if chosen_choice is None:
            response_lower = response.strip().lower()
            for i, choice in enumerate(choices):
                if choice.lower() in response_lower:
                    chosen_choice = chr(ord('A') + i)
                    break

        # Default to first choice if unclear
        if chosen_choice is None:
            chosen_choice = "A"

        # Convert choice letter back to actual answer text
        choice_index = ord(chosen_choice) - ord('A')
        if 0 <= choice_index < len(choices):
            result = choices[choice_index]
        else:
            result = choices[0]  # Default to first choice

        if verbose_progress:
            print(f"    ✅ Response: {chosen_choice} ({result}) (Verbose: {is_verbose})")

        return result, is_verbose

    except Exception as e:
        error_msg = f"Error processing {audio_path}: {e}"
        if verbose_progress:
            print(f"    ❌ {error_msg}")
        else:
            print(error_msg)
        return choices[0], False  # Return first choice as default

    finally:
        # Always remove VSV hooks after inference to prevent interference
        if vsv_applied:
            remove_vsv_layers(model, which_stack="decoder")
            if verbose_progress:
                print("    🔄 Vector steering hooks removed")


def load_mmau_dataset(file_path):
    """Load MMAU dataset from JSON file"""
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
            'question': item['question'],
            'choices': item['choices'],
            'answer': item['answer'],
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

    print(f"🎯 Vector steering {'ENABLED' if vsv_enabled else 'DISABLED'}")
    if vsv_enabled:
        print(f"   λ (steering strength): {vsv_lambda}")
        print(f"   β (layer multiplier): {vsv_beta}")
        print(f"   ℹ️  Steering vectors are NOT stored")
        print(f"   💡 Use MMAU_Qwen_inf_collection.py to collect vectors")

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
    verbose_count = 0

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

        question = sample["question"]
        choices = sample["choices"]
        answer = sample["answer"]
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
        response, is_verbose = inference(
            audio_path=audio_path,
            question=question,
            choices=choices,
            answer=answer,
            entry_id=entry_id
        )

        if is_verbose:
            verbose_count += 1

        # Record evaluation result (MMAU format)
        evaluation_result = [entry_id, audio_filename, question, str(choices), answer, response,
                           dataset_name, task, split, category, sub_category, difficulty,
                           vsv_enabled, vsv_lambda, vsv_beta, is_verbose]
        evaluation_results.append(evaluation_result)

        # Progress reporting
        if (idx + 1) % 50 == 0 or (idx + 1) == total_samples:
            correct = 0
            for r in evaluation_results:
                answer = r[4]  # answer field
                prediction = r[5]  # response field
                try:
                    choices = eval(r[3])  # choices field
                except:
                    choices = [answer]
                if string_match(answer, prediction, choices):
                    correct += 1
            accuracy = correct / len(evaluation_results) * 100
            elapsed_time = time.time() - start_time
            avg_time_per_sample = elapsed_time / (idx + 1)
            estimated_total_time = avg_time_per_sample * total_samples
            remaining_time = max(0.0, estimated_total_time - elapsed_time)

            print(f"  📈 Progress: {idx + 1}/{total_samples} | Current accuracy: {accuracy:.1f}% | "
                  f"Avg time/sample: {avg_time_per_sample:.1f}s | ETA: {remaining_time/60:.1f}m")

    # Calculate final statistics using string_match
    total_time = time.time() - start_time
    correct = 0
    for result in evaluation_results:
        answer = result[4]  # answer field
        prediction = result[5]  # response field
        try:
            choices = eval(result[3])  # choices field
        except:
            choices = [answer]
        if string_match(answer, prediction, choices):
            correct += 1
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
        split = r[8]  # split is at index 8
        if split not in split_stats:
            split_stats[split] = {'correct': 0, 'total': 0}
        split_stats[split]['total'] += 1
        answer = r[4]  # answer field
        prediction = r[5]  # response field
        try:
            choices = eval(r[3])  # choices field
        except:
            choices = [answer]
        if string_match(answer, prediction, choices):
            split_stats[split]['correct'] += 1

    print(f"\n📊 Results by split:")
    for split, stats in split_stats.items():
        acc = stats['correct'] / stats['total'] * 100
        print(f"  {split}: {acc:.1f}% ({stats['correct']}/{stats['total']})")

    # Category-wise statistics
    category_stats = {}
    for r in evaluation_results:
        category = r[9]  # category is at index 9
        # Safety check: ensure category is a string, not a list
        if isinstance(category, list):
            category = str(category)  # Convert list to string if needed
        if category not in category_stats:
            category_stats[category] = {'correct': 0, 'total': 0}
        category_stats[category]['total'] += 1
        answer = r[4]  # answer field
        prediction = r[5]  # response field
        try:
            choices = eval(r[3])  # choices field
        except:
            choices = [answer]
        if string_match(answer, prediction, choices):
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
            output_path = f"{name_parts[0]}_lambda{vsv_lambda}.{name_parts[1]}"
        else:
            output_path = f"{output_path}_lambda{vsv_lambda}"

    # Save results
    print(f"💾 Saving results to {output_path}...")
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

    print(f"\n🎉 MMAU inference completed successfully!")


def string_match(answer, prediction, choices):
    """
    Evaluate if prediction matches the answer using tokenization.

    Conditions:
    1. All tokens of the answer are in the prediction
    2. Prediction does not contain tokens from incorrect choices (excluding shared words)
    """
    def tokenize(text):
        """Convert to lowercase and find all word tokens"""
        return set(re.findall(r'\b\w+\b', text.lower()))

    # Tokenize prediction and answer
    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)

    if not prediction_tokens:
        return False

    # Tokenize incorrect choices and exclude tokens present in the answer
    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)

    # Condition 1: All tokens of the answer are in the prediction
    cond1 = answer_tokens.issubset(prediction_tokens)

    # Condition 2: Prediction does not contain any tokens from incorrect choices
    cond2 = prediction_tokens.isdisjoint(incorrect_tokens)

    return cond1 and cond2


def evaluate_results(csv_path):
    """
    Evaluate MMAU inference results from CSV file.

    Outputs statistics by:
    - Task (sound, music, speech)
    - Difficulty (easy, medium, hard)
    - Sub-category
    """
    print(f"\n📊 Evaluating results from: {csv_path}")

    if not os.path.exists(csv_path):
        print(f"❌ Results file not found: {csv_path}")
        return

    # Read CSV results
    results_data = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            results_data.append(row)

    if not results_data:
        print("❌ No results found in CSV file")
        return

    print(f"📈 Evaluating {len(results_data)} samples...")

    # Initialize metrics
    corr, total = 0, 0
    task_metrics = {'sound': [0, 0], 'music': [0, 0], 'speech': [0, 0]}
    diff_metrics = {'easy': [0, 0], 'hard': [0, 0], 'medium': [0, 0]}
    subcat_metrics = {}

    # Evaluate each sample
    for sample in results_data:
        answer = sample['answer']
        prediction = sample['response']
        task = sample['task']
        difficulty = sample['difficulty']
        subcat = sample.get('sub_category', None)

        # Parse choices from string representation
        try:
            choices = eval(sample['choices'])
        except:
            choices = [answer]

        # Initialize sub-category if needed
        if subcat and subcat not in subcat_metrics:
            subcat_metrics[subcat] = [0, 0]

        # Check if prediction matches answer
        match_result = string_match(answer, prediction, choices)

        if match_result:
            task_metrics[task][0] += 1
            diff_metrics[difficulty][0] += 1
            if subcat:
                subcat_metrics[subcat][0] += 1
            corr += 1

        total += 1
        task_metrics[task][1] += 1
        diff_metrics[difficulty][1] += 1
        if subcat:
            subcat_metrics[subcat][1] += 1

    # Print results
    print("\n" + "="*50)
    print("Task-wise Accuracy:")
    print("="*50)
    for task in ['sound', 'music', 'speech']:
        if task in task_metrics and task_metrics[task][1] > 0:
            n_correct, n_total = task_metrics[task]
            acc = (n_correct / n_total) * 100
            print(f"{task:15} : {acc:6.2f}% ({n_correct}/{n_total})")

    print("\n" + "="*50)
    print("Difficulty-wise Accuracy:")
    print("="*50)
    for diff in ['easy', 'medium', 'hard']:
        if diff in diff_metrics and diff_metrics[diff][1] > 0:
            n_correct, n_total = diff_metrics[diff]
            acc = (n_correct / n_total) * 100
            print(f"{diff:15} : {acc:6.2f}% ({n_correct}/{n_total})")

    if subcat_metrics:
        print("\n" + "="*50)
        print("Sub-category-wise Accuracy:")
        print("="*50)
        for subcat in sorted(subcat_metrics.keys()):
            n_correct, n_total = subcat_metrics[subcat]
            acc = (n_correct / n_total) * 100 if n_total > 0 else 0
            print(f"{subcat:30} : {acc:6.2f}% ({n_correct}/{n_total})")

    print("\n" + "="*50)
    print(f"Total Accuracy: {(corr/total) * 100:.2f}% ({corr}/{total})")
    print("="*50)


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

    # Evaluation options
    parser.add_argument("--evaluate", type=str, default=None,
                       help="Path to CSV results file to evaluate (skips inference)")

    args = parser.parse_args()

    # If evaluation-only mode
    if args.evaluate:
        evaluate_results(args.evaluate)
    else:
        main(args)
