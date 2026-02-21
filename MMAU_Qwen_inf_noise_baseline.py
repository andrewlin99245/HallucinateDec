#!/usr/bin/env python3
"""
Evaluate Qwen2-Audio-7B-Instruct on noise-augmented MMAU audio without vector
steering or sliding-window attention analysis. Each audio clip is wrapped with
matched-energy noise (before and after) and run once through the model to
measure baseline accuracy.
"""

import argparse
import ast
import csv
import json
import os
import random
import re
import sys
import time
from typing import List, Tuple

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

# Global model/processor handles (lazy-loaded)
model = None
processor = None


def initialize_model():
    """Initialize model and processor once."""
    global model, processor

    if model is not None and processor is not None:
        return

    model_path = "Qwen/Qwen2-Audio-7B-Instruct"
    print("🚀 Initializing model...")

    config = Qwen2AudioConfig.from_pretrained(model_path)
    config.attn_implementation = "eager"

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        model_path,
        config=config,
        dtype=torch.float16,
        device_map="auto",
        attn_implementation="eager",
    ).eval()

    processor = AutoProcessor.from_pretrained(model_path)
    print("✅ Model initialization complete!")


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to mono."""
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def _add_noise_padding(audio: np.ndarray) -> np.ndarray:
    """
    Prefix and suffix audio with noise whose combined duration and energy match
    the original audio.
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
    if noise_energy == 0:
        return audio
    scale = np.sqrt(audio_energy / noise_energy)
    total_noise *= scale

    # Split noise so original audio is centered in the padded clip
    noise1_len = original_len // 2
    noise2_len = original_len - noise1_len
    noise1 = total_noise[:noise1_len]
    noise2 = total_noise[noise1_len:noise1_len + noise2_len]
    return np.concatenate([noise1, audio, noise2]).astype(np.float32)


def load_audio_variants(audio_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load mono 16k audio and return raw plus noise-padded versions."""
    audio, _ = librosa.load(audio_path, sr=16000)
    audio = _ensure_mono(np.array(audio, dtype=np.float32))
    padded_audio = _add_noise_padding(audio)
    return audio, padded_audio


def format_multiple_choice_prompt(question: str, choices: List[str]) -> str:
    """Format a multiple-choice question with lettered options."""
    choice_text = ""
    for i, choice in enumerate(choices):
        letter = chr(ord("A") + i)
        choice_text += f"{letter}. {choice}\n"
    return f"{question}\n\n{choice_text.strip()}"


def build_prompt(question: str, choices: List[str]) -> str:
    """Construct the generation prompt asking for a letter-only answer."""
    question_text = question.strip()
    option_letters = [chr(ord("A") + i) for i in range(len(choices))]
    option_lines = [f"{letter}. {choice}" for letter, choice in zip(option_letters, choices)]
    options_block = "\n".join(option_lines)
    answer_instruction = f"Answer with ONLY the option letter ({'/'.join(option_letters)})."
    return f"{question_text}\n\n{options_block}\n\n{answer_instruction}"


def string_match(answer: str, prediction: str, choices: List[str]) -> bool:
    """
    Token-level matching used in other MMAU scripts.
    Conditions:
    1) All tokens of the answer are in the prediction.
    2) Prediction does not contain tokens from incorrect choices.
    """
    def tokenize(text: str):
        return set(re.findall(r"\b\w+\b", text.lower()))

    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)
    if not prediction_tokens:
        return False

    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)

    cond1 = answer_tokens.issubset(prediction_tokens)
    cond2 = prediction_tokens.isdisjoint(incorrect_tokens)
    return cond1 and cond2


def inference(audio_path: str, question: str, choices: List[str], verbose: bool = False):
    """Run a single inference pass on noise-padded audio."""
    if model is None or processor is None:
        initialize_model()

    if verbose:
        print(f"  🎵 Processing: {os.path.basename(audio_path)}")

    try:
        _, padded_audio = load_audio_variants(audio_path)

        formatted_prompt = format_multiple_choice_prompt(question, choices)
        modified_prompt = build_prompt(question, choices)

        if verbose:
            print(f"    📝 Formatted prompt:\\n{formatted_prompt}")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": audio_path},
                    {"type": "text", "text": modified_prompt},
                ],
            },
        ]

        if verbose:
            print("    📝 Applying chat template...")
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if verbose:
            print("    🎧 Loading and processing audio...")
        audios = [padded_audio] if padded_audio is not None else []

        if verbose:
            print("    🔧 Preparing model inputs...")
        inputs = processor(
            text=text,
            audio=audios,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(model.device).to(model.dtype)

        if verbose:
            print("    🧠 Generating response...")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=20, do_sample=False)

        if verbose:
            print("    📤 Decoding output...")
        output = output[:, inputs.input_ids.shape[1]:]
        response = processor.batch_decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        print(f"Model Response: {response}")

        response_stripped = response.strip()
        is_verbose = len(response_stripped) > 1

        response_clean = response.strip().upper()
        valid_choices = [chr(ord("A") + i) for i in range(len(choices))]
        chosen_choice = None

        if response_clean in valid_choices:
            chosen_choice = response_clean
        else:
            valid_letters = "".join(valid_choices)
            choice_patterns = [
                rf"^\(([{valid_letters}])\)\.?\s*",
                rf"^[{valid_letters}]\.?\s+\w+",
                rf"^([{valid_letters}])\)\s*",
                rf"^\(([{valid_letters}])\)",
                rf"^([{valid_letters}])\.",
                rf"^([{valid_letters}])$",
                rf"\b([{valid_letters}])\b",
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
                    chosen_choice = chr(ord("A") + i)
                    break

        if chosen_choice is None:
            chosen_choice = "A"

        choice_index = ord(chosen_choice) - ord("A")
        result = choices[choice_index] if 0 <= choice_index < len(choices) else choices[0]

        if verbose:
            print(f"    ✅ Response: {chosen_choice} ({result}) (Verbose: {is_verbose})")

        return result, is_verbose

    except Exception as e:
        error_msg = f"Error processing {audio_path}: {e}"
        if verbose:
            print(f"    ❌ {error_msg}")
        else:
            print(error_msg)
        return choices[0], False


def load_mmau_dataset(file_path: str):
    """Load MMAU dataset from JSON file."""
    print(f"📂 Loading MMAU dataset from: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"📊 Loaded {len(data)} samples")

    standardized_data = []
    for item in data:
        standardized_data.append(
            {
                "entry_id": item["id"],
                "audio_id": item["audio_id"],
                "question": item["question"],
                "choices": item["choices"],
                "answer": item["answer"],
                "dataset": item["dataset"],
                "task": item["task"],
                "split": item["split"],
                "category": item["category"],
                "sub_category": item["sub-category"],
                "difficulty": item["difficulty"],
            }
        )

    return standardized_data


def evaluate_results(rows: List[List[str]]):
    """Compute accuracy using string_match on collected rows."""
    correct = 0
    for r in rows:
        answer = r[4]
        prediction = r[5]
        try:
            choices = ast.literal_eval(r[3])
        except Exception:
            choices = [answer]
        if string_match(answer, prediction, choices):
            correct += 1
    total = len(rows)
    acc = correct / total * 100 if total else 0.0
    return acc, correct, total


def main(args):
    random.seed(args.seed)

    print("📊 Loading MMAU dataset...")
    dataset_samples = load_mmau_dataset(args.dataset_file)

    print("🔀 Shuffling dataset...")
    random.shuffle(dataset_samples)

    if args.max_samples is not None and args.max_samples < len(dataset_samples):
        dataset_samples = dataset_samples[: args.max_samples]
        print(f"🔢 Limited to {args.max_samples} samples for testing")

    total_samples = len(dataset_samples)
    print(f"📝 Dataset prepared: {total_samples} samples to process")

    initialize_model()

    evaluation_results = []
    verbose_count = 0
    start_time = time.time()

    print(f"🎯 Starting inference on {total_samples} samples...")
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

        response, is_verbose = inference(
            audio_path=audio_path,
            question=question,
            choices=choices,
            verbose=args.verbose,
        )

        if is_verbose:
            verbose_count += 1

        evaluation_result = [
            entry_id,
            audio_filename,
            question,
            str(choices),
            answer,
            response,
            dataset_name,
            task,
            split,
            category,
            sub_category,
            difficulty,
            False,  # vsv_enabled
            0.0,    # vsv_lambda
            0.0,    # vsv_beta
            is_verbose,
        ]
        evaluation_results.append(evaluation_result)

        if (idx + 1) % 50 == 0 or (idx + 1) == total_samples:
            acc, correct, _ = evaluate_results(evaluation_results)
            elapsed_time = time.time() - start_time
            avg_time_per_sample = elapsed_time / (idx + 1)
            estimated_total_time = avg_time_per_sample * total_samples
            remaining_time = max(0.0, estimated_total_time - elapsed_time)

            print(
                f"  📈 Progress: {idx + 1}/{total_samples} | "
                f"Current accuracy: {acc:.1f}% ({correct}/{len(evaluation_results)}) | "
                f"Avg time/sample: {avg_time_per_sample:.1f}s | ETA: {remaining_time/60:.1f}m"
            )

    acc, correct, total = evaluate_results(evaluation_results)
    verbose_percentage = verbose_count / total * 100 if total else 0.0
    total_time = time.time() - start_time

    print(f"\n🏁 Inference completed!")
    print(f"  📊 Final accuracy: {acc:.2f}% ({correct}/{total})")
    print(f"  💬 Verbose responses: {verbose_count}/{total} ({verbose_percentage:.1f}%)")
    print(f"  ⏱️  Total time: {total_time/60:.1f} minutes")
    print(f"  ⚡ Average time per sample: {total_time/total:.1f}s" if total else "")

    output_path = args.output_path
    print(f"💾 Saving results to {output_path}...")
    try:
        with open(output_path, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "entry_id",
                    "audio_filename",
                    "question",
                    "choices",
                    "answer",
                    "response",
                    "dataset",
                    "task",
                    "split",
                    "category",
                    "sub_category",
                    "difficulty",
                    "vsv_enabled",
                    "vsv_lambda",
                    "vsv_beta",
                    "is_verbose",
                ]
            )
            writer.writerows(evaluation_results)
        print(f"✅ Results saved to {output_path}")
    except Exception as e:
        print(f"❌ Error saving results: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MMAU audio understanding evaluation on noise-augmented audio (no VSV, no sliding windows)"
    )
    parser.add_argument(
        "--dataset_file",
        type=str,
        default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
        help="Path to MMAU JSON dataset file",
    )
    parser.add_argument(
        "--audio_root_dir",
        type=str,
        default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
        help="Directory containing MMAU audio files",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="mmau_evaluation_result_noise_baseline.csv",
        help="Where to write the CSV results",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Print per-sample debug info")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples for quick tests")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")

    args = parser.parse_args()
    main(args)
