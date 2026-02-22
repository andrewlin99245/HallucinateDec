#!/usr/bin/env python3
"""
Qwen composed audio attention analysis on synthetic audios.
Uses the same inference method as Animal_Qwen_inf_composed_focus.py.
"""

import argparse
import csv
import json
import math
import os
import time
from typing import List

import numpy as np
from tqdm import tqdm

from Animal_Qwen_inf_composed_focus import (
    GAP_SAMPLES,
    analyze_composed_audio,
    initialize_model,
    load_raw_audio,
)

LANGUAGE_LABELS = {"English", "French", "Chinese", "Japanese"}


def load_synthetic_metadata(metadata_path: str, audio_dir: str) -> List[dict]:
    entries = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            audio_file = row["file"]
            labels = [row["label_1"], row["label_2"], row["label_3"]]
            entries.append({
                "audio_file": audio_file,
                "audio_path": os.path.join(audio_dir, audio_file),
                "labels": labels,
            })
    return entries


def infer_domains_for_labels(labels: List[str]) -> List[str]:
    return ["language" if lbl in LANGUAGE_LABELS else "animal" for lbl in labels]


def estimate_clip_boundaries_from_gaps(total_samples: int, gap_samples: int, num_clips: int):
    if num_clips <= 0:
        return [], []
    if num_clips == 1:
        return [0], [total_samples]
    effective = total_samples - gap_samples * (num_clips - 1)
    clip_len = max(1, int(round(effective / num_clips)))
    clip_starts = []
    clip_lengths = []
    for i in range(num_clips):
        start = int(round(i * (clip_len + gap_samples)))
        if i == num_clips - 1:
            length = max(1, total_samples - start)
        else:
            length = clip_len
        clip_starts.append(start)
        clip_lengths.append(length)
    return clip_starts, clip_lengths


def main(args):
    entries = load_synthetic_metadata(args.metadata_path, args.audio_dir)
    if not entries:
        raise RuntimeError("No synthetic audio entries found")

    if args.focus_json:
        with open(args.focus_json, "r", encoding="utf-8") as f:
            focus_data = json.load(f)
        focus_records = focus_data.get("records", [])
        focus_records = [r for r in focus_records if "mean_overlap" in r]
        focus_records.sort(key=lambda r: r.get("mean_overlap", float("-inf")), reverse=True)
        top_n = max(1, math.ceil(len(focus_records) * args.top_fraction))
        top_audio_files = {r.get("audio_file") for r in focus_records[:top_n]}
        entries = [e for e in entries if e.get("audio_file") in top_audio_files]
        if not entries:
            raise RuntimeError("No entries matched top focus audio list")

    initialize_model()

    records = []
    all_overlaps = []
    trial_mean_overlaps = []
    start_time = time.time()

    for idx, entry in enumerate(tqdm(entries, desc="Processing audios", unit="audio")):
        audio = load_raw_audio(entry["audio_path"])
        total_samples = len(audio)
        clip_starts, clip_lengths = estimate_clip_boundaries_from_gaps(
            total_samples, GAP_SAMPLES, len(entry["labels"])
        )
        labels = entry["labels"]
        domains = infer_domains_for_labels(labels)

        clip_results = analyze_composed_audio(
            entry["audio_path"], audio,
            labels, domains, clip_starts, clip_lengths, total_samples,
            args.vsv_lambda, args.vsv_beta,
            debug=args.debug,
        )

        trial_overlaps = [r["overlap_pct"] for r in clip_results]
        mean_overlap = float(np.mean(trial_overlaps)) if trial_overlaps else 0.0
        all_overlaps.extend(trial_overlaps)
        trial_mean_overlaps.append(mean_overlap)

        records.append({
            "audio_index": idx,
            "audio_file": entry["audio_file"],
            "audio_path": entry["audio_path"],
            "labels": labels,
            "domains": domains,
            "clip_starts": clip_starts,
            "clip_lengths": clip_lengths,
            "mean_overlap": mean_overlap,
            "clip_results": clip_results,
        })

    elapsed = time.time() - start_time

    output_payload = {
        "config": {
            "metadata_path": args.metadata_path,
            "audio_dir": args.audio_dir,
            "num_audios": len(records),
            "focus_json": args.focus_json,
            "top_fraction": args.top_fraction,
            "vsv_lambda": args.vsv_lambda,
            "vsv_beta": args.vsv_beta,
            "gap_samples": GAP_SAMPLES,
            "elapsed_sec": elapsed,
        },
        "stats": {
            "overall_mean_overlap_pct": float(np.mean(all_overlaps)) if all_overlaps else 0.0,
            "overall_std_overlap_pct": float(np.std(all_overlaps)) if all_overlaps else 0.0,
            "per_audio_mean_overlap_pct": float(np.mean(trial_mean_overlaps)) if trial_mean_overlaps else 0.0,
            "per_audio_std_overlap_pct": float(np.std(trial_mean_overlaps)) if trial_mean_overlaps else 0.0,
            "total_clip_queries": len(all_overlaps),
        },
        "records": records,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\nDetailed results saved to {args.output_json}")

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "audio_index", "audio_file", "clip_index", "label", "domain",
            "clip_token_start", "clip_token_len",
            "window_start", "window_end",
            "overlap_pct", "mean_gain",
        ])
        for r in records:
            for ci, cr in enumerate(r["clip_results"]):
                writer.writerow([
                    r["audio_index"], r["audio_file"], cr["clip_index"], cr["label"], r["domains"][ci],
                    cr["clip_token_start"], cr["clip_token_len"],
                    cr["window_start"], cr["window_end"],
                    cr["overlap_pct"], cr["mean_gain"],
                ])
    print(f"CSV results saved to {args.output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Qwen composed-audio attention analysis on synthetic audios"
    )
    parser.add_argument("--metadata_path", type=str,
                        default="/work/andrew99245/audios/sythetic/metadata.csv",
                        help="Path to synthetic metadata CSV")
    parser.add_argument("--audio_dir", type=str,
                        default="/work/andrew99245/audios/sythetic/audio",
                        help="Directory containing synthetic audio files")
    parser.add_argument("--output_json", type=str,
                        default="animal_qwen_synthetic_focus_top50.json",
                        help="Output path for detailed JSON results")
    parser.add_argument("--output_csv", type=str,
                        default="animal_qwen_synthetic_focus_top50.csv",
                        help="Output path for compact CSV results")
    parser.add_argument("--focus_json", type=str,
                        default="/home/andrew99245/HallucinateDec/animal_af3_synthetic_focus.json",
                        help="Focus JSON to filter top-performing audios")
    parser.add_argument("--top_fraction", type=float, default=0.5,
                        help="Top fraction of audios to keep based on mean_overlap")
    parser.add_argument("--vsv_lambda", type=float, default=0.1,
                        help="Vector steering strength (lambda). Default: 0.1")
    parser.add_argument("--vsv_beta", type=float, default=0.0,
                        help="Layer-specific steering multiplier (beta). Default: 0.0")
    parser.add_argument("--debug", action="store_true",
                        help="Print per-window gain values for diagnosing VSV effectiveness")

    args = parser.parse_args()
    main(args)
