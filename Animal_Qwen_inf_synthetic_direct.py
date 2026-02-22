#!/usr/bin/env python3
"""
Direct Qwen2-Audio inference on synthetic 3-clip audios.
Prompt asks for the start time (seconds) of a target event with known duration.
Metric: overlap percentage between predicted window and the true event window.
"""

import argparse
import json
import math
import os
import re
import time
from typing import Dict, List, Optional

import librosa
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
from transformers.models.qwen2_audio.configuration_qwen2_audio import Qwen2AudioConfig

MODEL_PATH = "Qwen/Qwen2-Audio-7B-Instruct"
LANGUAGE_LABELS = {"English", "French", "Chinese", "Japanese"}
SAMPLE_RATE = 16000
PROMPT_TEMPLATE = (
    "This audio contains three sound events in sequence. "
    "The {label_phrase} lasts {duration_sec:.2f} seconds. "
    "What is the starting time (in seconds) of this event from the beginning of the audio? "
    "Output only the start time as a number."
)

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


def run_generate(audio_path: str, audio_array: np.ndarray, prompt: str,
                 max_new_tokens: int = 10) -> str:
    messages = build_messages(audio_path, prompt)
    inputs = build_inputs(messages, audio=audio_array)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_only = gen_ids[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(
        gen_only, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return decoded.strip()


def infer_domain(label: str) -> str:
    return "language" if label in LANGUAGE_LABELS else "animal"


def build_prompt(label: str, domain: str, duration_sec: float) -> str:
    if domain == "language":
        label_phrase = f"{label} speaking"
    else:
        label_phrase = f"sound of {label}"
    return PROMPT_TEMPLATE.format(label_phrase=label_phrase, duration_sec=duration_sec)


def parse_start_time_sec(text: str) -> Optional[float]:
    text_lower = text.strip().lower()
    if not text_lower:
        return None

    start_re = re.compile(r"(?:start|begin|beginning)[^0-9-]*(-?\d+(?:\.\d+)?)")
    line_num_re = re.compile(r"\s*(-?\d+(?:\.\d+)?)\s*(s|sec|secs|seconds)?\s*$")
    num_re = re.compile(r"-?\d+(?:\.\d+)?")

    lines = [ln.strip() for ln in text_lower.splitlines() if ln.strip()]
    for line in reversed(lines):
        match = start_re.search(line)
        if match:
            return float(match.group(1))
        match = line_num_re.fullmatch(line)
        if match:
            return float(match.group(1))

    match = start_re.search(text_lower)
    if match:
        return float(match.group(1))

    numbers = num_re.findall(text_lower)
    if len(numbers) == 1:
        return float(numbers[0])
    return None


def compute_overlap_pct(true_start: float, duration: float, pred_start: Optional[float]) -> float:
    if pred_start is None or duration <= 0:
        return 0.0
    true_end = true_start + duration
    pred_end = pred_start + duration
    overlap = max(0.0, min(pred_end, true_end) - max(pred_start, true_start))
    return (overlap / duration) * 100.0


def load_top_focus_records(focus_json_path: str, top_fraction: float) -> List[Dict]:
    with open(focus_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records", [])
    records = [r for r in records if "mean_overlap" in r]
    records.sort(key=lambda r: r.get("mean_overlap", float("-inf")), reverse=True)
    top_n = max(1, math.ceil(len(records) * top_fraction))
    return records[:top_n]


def main(args) -> None:
    focus_records = load_top_focus_records(args.focus_json, args.top_fraction)
    if not focus_records:
        raise RuntimeError("No records found in focus JSON")

    initialize_model()

    records = []
    all_overlaps = []
    per_audio_overlaps = []
    processed = 0
    start_time = time.time()
    debug_left = args.debug_limit if args.debug_print else 0

    for idx, entry in enumerate(tqdm(focus_records, desc="Processing audios", unit="audio")):
        audio_file = entry.get("audio_file")
        audio_path = entry.get("audio_path") or (os.path.join(args.audio_dir, audio_file) if audio_file else None)
        if not audio_path:
            print("Missing audio path in record")
            continue
        if not os.path.exists(audio_path):
            print(f"Missing audio: {audio_path}")
            continue
        audio = load_raw_audio(audio_path)

        labels = entry.get("labels", [])
        domains = entry.get("domains") or [infer_domain(lbl) for lbl in labels]
        clip_starts = entry.get("clip_starts", [])
        clip_lengths = entry.get("clip_lengths", [])
        if not (labels and clip_starts and clip_lengths):
            print(f"Missing labels/clip info for {audio_file}")
            continue
        if not (len(labels) == len(clip_starts) == len(clip_lengths) == len(domains)):
            print(f"Label/clip length mismatch for {audio_file}")
            continue

        clip_results = []
        clip_overlaps = []

        for clip_idx, (label, domain, start_samp, length_samp) in enumerate(
            zip(labels, domains, clip_starts, clip_lengths), start=1
        ):
            duration_sec = float(length_samp) / SAMPLE_RATE
            true_start_sec = float(start_samp) / SAMPLE_RATE
            prompt = build_prompt(label, domain, duration_sec)
            response = run_generate(audio_path, audio, prompt, max_new_tokens=args.max_new_tokens)
            if debug_left > 0:
                print(f"[debug] audio={audio_file} clip={clip_idx} label={label} domain={domain}")
                print(f"[debug] true_start_sec={true_start_sec:.3f} duration_sec={duration_sec:.3f}")
                print(f"[debug] prompt={prompt!r}")
                print(f"[debug] response={response!r}")
                debug_left -= 1
            predicted_start_sec = parse_start_time_sec(response)
            overlap_pct = compute_overlap_pct(true_start_sec, duration_sec, predicted_start_sec)
            clip_overlaps.append(overlap_pct)
            clip_results.append({
                "clip_index": clip_idx,
                "label": label,
                "domain": domain,
                "clip_start_sec": true_start_sec,
                "clip_duration_sec": duration_sec,
                "prompt": prompt,
                "response": response,
                "predicted_start_sec": predicted_start_sec,
                "overlap_pct": overlap_pct,
            })

        mean_overlap = float(np.mean(clip_overlaps)) if clip_overlaps else 0.0
        all_overlaps.extend(clip_overlaps)
        per_audio_overlaps.append(mean_overlap)

        records.append({
            "audio_index": entry.get("audio_index", idx),
            "audio_file": audio_file,
            "audio_path": audio_path,
            "labels": labels,
            "domains": domains,
            "clip_starts": clip_starts,
            "clip_lengths": clip_lengths,
            "mean_overlap_pct": mean_overlap,
            "clip_results": clip_results,
        })
        processed += 1
        if processed % args.print_every == 0:
            running_mean = sum(per_audio_overlaps) / len(per_audio_overlaps)
            print(f"Running mean_overlap_pct after {processed} audios: {running_mean:.2f}")

    elapsed = time.time() - start_time
    output_payload = {
        "config": {
            "audio_dir": args.audio_dir,
            "num_audios": len(records),
            "focus_json": args.focus_json,
            "top_fraction": args.top_fraction,
            "prompt_template": PROMPT_TEMPLATE,
            "max_new_tokens": args.max_new_tokens,
            "sample_rate": SAMPLE_RATE,
            "elapsed_sec": elapsed,
        },
        "stats": {
            "overall_mean_overlap_pct": float(np.mean(all_overlaps)) if all_overlaps else 0.0,
            "overall_std_overlap_pct": float(np.std(all_overlaps)) if all_overlaps else 0.0,
            "per_audio_mean_overlap_pct": float(np.mean(per_audio_overlaps)) if per_audio_overlaps else 0.0,
            "per_audio_std_overlap_pct": float(np.std(per_audio_overlaps)) if per_audio_overlaps else 0.0,
            "total_clip_queries": len(all_overlaps),
        },
        "records": records,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\nDetailed results saved to {args.output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Direct Qwen2-Audio inference on synthetic 3-clip audios with timestamp overlap scoring"
    )
    parser.add_argument(
        "--audio_dir",
        type=str,
        default="/work/andrew99245/audios/sythetic/audio",
        help="Directory containing synthetic audio files",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="animal_qwen_synthetic_direct_top50.json",
        help="Output path for detailed JSON results",
    )
    parser.add_argument(
        "--focus_json",
        type=str,
        default="/home/andrew99245/HallucinateDec/animal_af3_synthetic_focus.json",
        help="Focus JSON to filter top-performing audios",
    )
    parser.add_argument(
        "--top_fraction",
        type=float,
        default=0.5,
        help="Top fraction of audios to keep based on mean_overlap",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=10,
        help="Max new tokens to generate for each query",
    )
    parser.add_argument(
        "--print_every",
        type=int,
        default=1,
        help="Print running mean every N audios",
    )
    parser.add_argument(
        "--debug_print",
        action="store_true",
        help="Print prompt/response pairs for a few clips",
    )
    parser.add_argument(
        "--debug_limit",
        type=int,
        default=6,
        help="Number of clip responses to print when --debug_print is set",
    )

    args = parser.parse_args()
    main(args)
