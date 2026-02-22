#!/usr/bin/env python3
"""
Collect per-layer proportions of attention mass assigned to audio tokens on MMAU-mini.
Methods: default, focused, audio_vsv, text_vsv. Forward pass only (no generation).
"""

import argparse
import json
import os
import random
import time
from typing import Dict, List

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

from src.models.steering_vector import obtain_vsv
from src.layers.llm_layer import add_vsv_layers, remove_vsv_layers

AUDIO_TOKEN_ID = 151646
MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
SAMPLE_RATE = 16000
FOCUS_PREFIX = "Focus on the given audio and answer the following question."
TEXT_VSV_SUFFIX = "Given the question, focus on the most relevants parts of the audio."
TEXT_VSV_NEG = "Focus on the entire audio."

model = None
processor = None


def initialize_model() -> None:
    """Initialize Qwen2-Audio model and processor."""
    global model, processor
    print("Initializing Qwen2-Audio...")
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
    print("Model initialization complete!")


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.shape[0] <= audio.shape[-1]:
        return np.mean(audio, axis=0)
    return np.mean(audio, axis=-1)


def load_raw_audio(audio_path: str) -> np.ndarray:
    audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE)
    return _ensure_mono(np.array(audio, dtype=np.float32))


def build_messages(wav_path: str, prompt: str):
    return [{
        "role": "user",
        "content": [
            {"type": "audio", "audio_url": wav_path},
            {"type": "text", "text": prompt},
        ],
    }]


def build_inputs(messages, audio=None):
    global model, processor
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if audio is None:
        inputs = processor(text=text, return_tensors="pt", padding=True)
    else:
        inputs = processor(
            text=text, audio=[audio], sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True
        )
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


def identify_audio_tokens(input_ids: torch.Tensor) -> np.ndarray:
    return (input_ids == AUDIO_TOKEN_ID).cpu().numpy()


def format_multiple_choice_prompt(question: str, choices: List[str]) -> str:
    choice_text = ""
    for i, choice in enumerate(choices):
        letter = chr(ord('A') + i)
        choice_text += f"{letter}. {choice}\n"
    return f"{question}\n\n{choice_text.strip()}"


def build_default_prompt(question: str, choices: List[str]) -> str:
    formatted = format_multiple_choice_prompt(question, choices)
    option_letters = '/'.join([chr(ord('A') + i) for i in range(len(choices))])
    return f"{formatted} Answer with ONLY the option letter ({option_letters})."


def compute_vsv_audio(audio_path: str, audio: np.ndarray, prompt: str) -> torch.Tensor:
    silent_audio = np.zeros_like(audio, dtype=np.float32)
    messages_pos = build_messages(wav_path=audio_path, prompt=prompt)
    pos_inputs = build_inputs(messages_pos, audio=audio)
    messages_neg = build_messages(wav_path=audio_path, prompt=prompt)
    neg_inputs = build_inputs(messages_neg, audio=silent_audio)
    with torch.no_grad():
        vsv = obtain_vsv(model, [[neg_inputs, pos_inputs]])
    return vsv.to(model.device)


def compute_vsv_text(audio_path: str, audio: np.ndarray, prompt: str) -> torch.Tensor:
    vp_prompt = f"{prompt}\n{TEXT_VSV_SUFFIX}"
    messages_pos = build_messages(wav_path=audio_path, prompt=vp_prompt)
    pos_inputs = build_inputs(messages_pos, audio=audio)
    messages_neg = build_messages(wav_path=audio_path, prompt=TEXT_VSV_NEG)
    neg_inputs = build_inputs(messages_neg, audio=audio)
    with torch.no_grad():
        vsv = obtain_vsv(model, [[neg_inputs, pos_inputs]])
    return vsv.to(model.device)


def compute_audio_attention_proportions(attentions, audio_mask: np.ndarray) -> List[float]:
    audio_positions = np.where(audio_mask[0])[0]
    proportions = []
    for attn in attentions:
        if attn is None:
            proportions.append(0.0)
            continue
        attn_avg = attn.mean(dim=1)[0].float().cpu().numpy()
        total = float(attn_avg.sum())
        audio_sum = float(attn_avg[:, audio_positions].sum()) if audio_positions.size else 0.0
        proportions.append((audio_sum / total * 100.0) if total > 0 else 0.0)
    return proportions


def run_forward_with_attn(audio_path: str, audio: np.ndarray, prompt: str,
                          apply_vsv: bool = False, vsv: torch.Tensor = None,
                          vsv_lambda: float = 0.1) -> List[float]:
    inputs = build_inputs(build_messages(audio_path, prompt), audio=audio)
    applied = False
    if apply_vsv and vsv is not None:
        add_vsv_layers(model, vsv=vsv, lam=vsv_lambda, which_stack="decoder")
        applied = True
    with torch.no_grad():
        output = model(**inputs, output_attentions=True)
    if applied:
        remove_vsv_layers(model, which_stack="decoder")
    audio_mask = identify_audio_tokens(inputs["input_ids"])
    return compute_audio_attention_proportions(output.attentions, audio_mask)


def load_mmau_dataset(file_path: str) -> List[Dict]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    standardized = []
    for item in data:
        standardized.append({
            "entry_id": item["id"],
            "audio_id": item["audio_id"],
            "question": item["question"],
            "choices": item["choices"],
            "answer": item["answer"],
            "dataset": item.get("dataset"),
            "task": item.get("task"),
            "split": item.get("split"),
            "category": item.get("category"),
            "sub_category": item.get("sub-category"),
            "difficulty": item.get("difficulty"),
        })
    return standardized


def summarize_layer_stats(records: List[Dict], methods: List[str], layer_count: int) -> Dict:
    stats = {}
    for method in methods:
        per_layer = [[] for _ in range(layer_count)]
        for r in records:
            vals = r["methods"].get(method)
            if not vals:
                continue
            for i, v in enumerate(vals):
                per_layer[i].append(v)
        mean = [float(np.mean(v)) if v else 0.0 for v in per_layer]
        std = [float(np.std(v)) if v else 0.0 for v in per_layer]
        stats[method] = {"mean": mean, "std": std}
    return stats


def main(args) -> None:
    dataset = load_mmau_dataset(args.dataset_file)
    if args.shuffle:
        random.shuffle(dataset)
    if args.max_samples and args.max_samples < len(dataset):
        dataset = dataset[:args.max_samples]

    initialize_model()

    methods = ["default", "focused", "audio_vsv", "text_vsv"]
    records = []
    layer_count = None
    start_time = time.time()

    for sample in tqdm(dataset, desc="Processing samples", unit="sample"):
        audio_filename = os.path.basename(sample["audio_id"])
        audio_path = os.path.join(args.audio_root_dir, audio_filename)
        if not os.path.exists(audio_path):
            print(f"Warning: audio not found: {audio_path}")
            continue

        audio = load_raw_audio(audio_path)
        prompt_default = build_default_prompt(sample["question"], sample["choices"])
        prompt_focused = f"{FOCUS_PREFIX}\n{prompt_default}"

        method_results = {}

        # Default
        method_results["default"] = run_forward_with_attn(
            audio_path, audio, prompt_default, apply_vsv=False, vsv=None, vsv_lambda=args.vsv_lambda
        )

        # Focused
        method_results["focused"] = run_forward_with_attn(
            audio_path, audio, prompt_focused, apply_vsv=False, vsv=None, vsv_lambda=args.vsv_lambda
        )

        # Audio VSV
        vsv_audio = compute_vsv_audio(audio_path, audio, prompt_default)
        method_results["audio_vsv"] = run_forward_with_attn(
            audio_path, audio, prompt_default, apply_vsv=True, vsv=vsv_audio, vsv_lambda=args.vsv_lambda
        )

        # Text VSV
        vsv_text = compute_vsv_text(audio_path, audio, prompt_default)
        method_results["text_vsv"] = run_forward_with_attn(
            audio_path, audio, prompt_default, apply_vsv=True, vsv=vsv_text, vsv_lambda=args.vsv_lambda
        )

        if layer_count is None:
            layer_count = len(method_results["default"])

        records.append({
            "entry_id": sample["entry_id"],
            "audio_file": audio_filename,
            "methods": method_results,
        })

    if layer_count is None:
        raise RuntimeError("No samples were processed.")

    elapsed = time.time() - start_time
    output = {
        "config": {
            "dataset_file": args.dataset_file,
            "audio_root_dir": args.audio_root_dir,
            "num_samples": len(records),
            "methods": methods,
            "vsv_lambda": args.vsv_lambda,
            "sample_rate": SAMPLE_RATE,
            "elapsed_sec": elapsed,
        },
        "layer_names": [f"layer_{i}" for i in range(layer_count)],
        "stats": summarize_layer_stats(records, methods, layer_count),
        "records": records,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved attention proportions to {args.output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Track per-layer audio attention proportions on MMAU-mini (Qwen2-Audio)"
    )
    parser.add_argument("--dataset_file", type=str,
                        default="/work/andrew99245/audios/MMAU/mmau-test-mini.json",
                        help="Path to MMAU dataset JSON file")
    parser.add_argument("--audio_root_dir", type=str,
                        default="/work/andrew99245/audios/MMAU/MMAUaudio/test-mini-audios",
                        help="Root directory containing MMAU audio files")
    parser.add_argument("--output_json", type=str,
                        default="mmau_qwen_audio_attn_proportions.json",
                        help="Output path for JSON results")
    parser.add_argument("--vsv_lambda", type=float, default=0.1,
                        help="Vector steering strength (lambda)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples to process")
    parser.add_argument("--shuffle", action="store_true",
                        help="Shuffle dataset before processing")

    args = parser.parse_args()
    main(args)
