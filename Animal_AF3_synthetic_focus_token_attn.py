#!/usr/bin/env python3
"""
Collect per-audio token attention sums for top synthetic audios.

Filters top 50% by mean_overlap from animal_af3_synthetic_focus.json,
then keeps only audios with 3 clips of length 80000.
For each audio, runs 4 passes:
  1) baseline (no VSV)
  2) VSV for label 1
  3) VSV for label 2
  4) VSV for label 3
Records the sum of attention over all layers for each audio token.
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from Animal_AF3_inf_composed_focus import (
    INFERENCE_TEMPLATE,
    compute_vsv_for_audio,
    initialize_model,
    load_raw_audio,
    run_forward_with_attn,
)

LANGUAGE_LABELS = {"English", "French", "Chinese", "Japanese"}


def infer_domains_for_labels(labels: List[str]) -> List[str]:
    return ["language" if lbl in LANGUAGE_LABELS else "animal" for lbl in labels]


def build_vsv_prompt(label: str, domain: str) -> str:
    if domain == "language":
        return f"Which part of the audio has {label} speaking?"
    return f"Which part of the audio has sound of {label}?"


def load_filtered_records(focus_json_path: str, top_fraction: float) -> List[Dict]:
    with open(focus_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    records = data.get("records", [])
    records = [r for r in records if "mean_overlap" in r]
    records.sort(key=lambda r: r.get("mean_overlap", float("-inf")), reverse=True)
    top_n = max(1, math.ceil(len(records) * top_fraction))
    top_records = records[:top_n]
    filtered = []
    for r in top_records:
        lengths = r.get("clip_lengths")
        if not lengths or len(lengths) != 3:
            continue
        if all(int(l) == 80000 for l in lengths):
            filtered.append(r)
    return filtered


def compute_audio_token_attention_sums(attn_dict: Dict[str, np.ndarray],
                                       audio_positions: np.ndarray) -> List[float]:
    if audio_positions.size == 0:
        return []
    total = None
    layer_names = sorted(attn_dict.keys(), key=lambda x: int(x.split("_")[1]))
    for ln in layer_names:
        attn = attn_dict[ln]
        layer_sum = attn.sum(dim=(0, 1, 2)).cpu().numpy()
        audio_sum = layer_sum[audio_positions].astype(np.float64)
        if total is None:
            total = audio_sum
        else:
            total += audio_sum
    return total.tolist() if total is not None else []


def run_attention_sum(audio_path: str, audio: np.ndarray, prompt: str,
                      vsv=None, vsv_lambda: float = 0.1) -> List[float]:
    attn_dict, audio_mask = run_forward_with_attn(
        audio_path, prompt, audio,
        apply_vsv=bool(vsv is not None),
        vsv=vsv,
        vsv_lambda=vsv_lambda,
        vsv_beta=0.0,
    )
    audio_positions = np.where(audio_mask[0])[0]
    return compute_audio_token_attention_sums(attn_dict, audio_positions)


def main(args) -> None:
    records = load_filtered_records(args.focus_json, args.top_fraction)
    if not records:
        raise RuntimeError("No records matched the filter criteria.")

    initialize_model()

    output_records = []
    start_time = time.time()

    for r in tqdm(records, desc="Processing audios", unit="audio"):
        audio_path = r.get("audio_path")
        if not audio_path:
            audio_file = r.get("audio_file")
            if audio_file:
                audio_path = os.path.join(args.audio_dir, audio_file)
        if not audio_path or not os.path.exists(audio_path):
            print(f"Missing audio: {audio_path}")
            continue

        audio = load_raw_audio(audio_path)
        labels = r.get("labels", [])
        domains = r.get("domains") or infer_domains_for_labels(labels)
        if len(labels) != 3:
            print(f"Skipping (labels not length 3): {audio_path}")
            continue

        run_order = ["baseline", "vsv_label1", "vsv_label2", "vsv_label3"]
        attn_sums_by_run = []

        # Baseline
        attn_sums_by_run.append(
            run_attention_sum(audio_path, audio, INFERENCE_TEMPLATE, vsv=None, vsv_lambda=args.vsv_lambda)
        )

        # VSV per label
        for label, domain in zip(labels, domains):
            vp_prompt = build_vsv_prompt(label, domain)
            vsv = compute_vsv_for_audio(audio_path, vp_prompt, audio_override=audio)
            attn_sums_by_run.append(
                run_attention_sum(audio_path, audio, INFERENCE_TEMPLATE, vsv=vsv, vsv_lambda=args.vsv_lambda)
            )

        audio_token_count = len(attn_sums_by_run[0]) if attn_sums_by_run else 0
        output_records.append({
            "audio_file": r.get("audio_file"),
            "audio_path": audio_path,
            "labels": labels,
            "clip_lengths": r.get("clip_lengths"),
            "audio_token_count": audio_token_count,
            "run_order": run_order,
            "attn_sums_by_run": attn_sums_by_run,
        })

    elapsed = time.time() - start_time
    output_payload = {
        "config": {
            "focus_json": args.focus_json,
            "audio_dir": args.audio_dir,
            "top_fraction": args.top_fraction,
            "vsv_lambda": args.vsv_lambda,
            "elapsed_sec": elapsed,
        },
        "records": output_records,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output_payload, f)
    print(f"Saved attention sums to {args.output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect per-token attention sums for top synthetic AF3 audios"
    )
    parser.add_argument("--focus_json", type=str,
                        default="/home/andrew99245/HallucinateDec/animal_af3_synthetic_focus.json",
                        help="Path to animal_af3_synthetic_focus.json")
    parser.add_argument("--audio_dir", type=str,
                        default="/work/andrew99245/audios/sythetic/audio",
                        help="Directory containing synthetic audio files")
    parser.add_argument("--top_fraction", type=float, default=0.5,
                        help="Top fraction of audios to keep based on mean_overlap")
    parser.add_argument("--vsv_lambda", type=float, default=0.1,
                        help="Vector steering strength (lambda)")
    parser.add_argument("--output_json", type=str,
                        default="animal_af3_synthetic_focus_token_attn.json",
                        help="Output path for JSON results")

    args = parser.parse_args()
    main(args)
