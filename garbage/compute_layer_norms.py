#!/usr/bin/env python3
"""
Compute per-layer L2 norms for V_p, V_n, V_listen, and V_broke hidden states,
and generate diagnostic plots separating correct vs. incorrect predictions.

This script builds on the data collection pipeline in
`Audiocap_Qwen_vector_comparison_listen.py`, reusing its model-loading and
audio-handling utilities. Results are saved as JSON alongside PNG plots that
summarise the layerwise norms.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

import Audiocap_Qwen_vector_comparison_listen as base


VectorName = str
LayerNorms = List[float]


def ensure_matplotlib(show: bool):
    """Lazy-import matplotlib with a non-GUI backend unless plots are shown."""
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        return matplotlib, plt
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib is required for plotting. Install it with `pip install matplotlib`."
        ) from exc


def compute_layer_norms(vectors: Dict[VectorName, torch.Tensor]) -> Dict[VectorName, LayerNorms]:
    """
    Convert hidden state matrices into per-layer L2 norms.

    Args:
        vectors: mapping from vector name to tensor of shape [num_layers, hidden_dim]

    Returns:
        Dictionary mapping vector name -> list of L2 norms (one per layer)
    """
    norms: Dict[VectorName, LayerNorms] = {}
    for name, tensor in vectors.items():
        norms[name] = torch.norm(tensor, p=2, dim=1).cpu().numpy().tolist()
    return norms


def stack_norms(results: List[Dict], vector_name: VectorName, want_correct: bool) -> np.ndarray:
    """
    Stack norms across samples filtered by correctness.

    Args:
        want_correct: If True, include only correct samples; if False, include only incorrect samples.

    Returns:
        ndarray of shape [num_samples, num_layers] or empty array if no samples.
    """
    arrays: List[np.ndarray] = []
    for sample in results:
        is_correct = (sample["response"].strip().lower() == sample["label"].strip().lower())
        # Skip sample if its correctness doesn't match what we want
        if is_correct != want_correct:
            continue
        values = sample["norms"].get(vector_name)
        if not values:
            continue
        arrays.append(np.asarray(values, dtype=np.float64))

    if not arrays:
        return np.empty((0, 0), dtype=np.float64)
    return np.stack(arrays, axis=0)


def summarise_norms(results: List[Dict], vector_names: List[VectorName]) -> Dict[str, Dict]:
    """
    Compute mean/std statistics for each vector type split by correctness.
    """
    summary = {}
    for name in vector_names:
        correct = stack_norms(results, name, True)
        incorrect = stack_norms(results, name, False)

        summary[name] = {
            "correct": {
                "count": int(correct.shape[0]),
                "mean": correct.mean(axis=0).tolist() if correct.size else [],
                "std": correct.std(axis=0, ddof=1).tolist() if correct.shape[0] > 1 else [],
            },
            "incorrect": {
                "count": int(incorrect.shape[0]),
                "mean": incorrect.mean(axis=0).tolist() if incorrect.size else [],
                "std": incorrect.std(axis=0, ddof=1).tolist() if incorrect.shape[0] > 1 else [],
            },
        }
    return summary


def plot_norms(summary: Dict[str, Dict], output_dir: Path, show: bool) -> List[Path]:
    """
    Render all four vector types in a single combined plot.
    """
    if not summary:
        return []

    vector_names = list(summary.keys())
    _, plt = ensure_matplotlib(show)
    if not show:
        plt.ioff()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a single figure with all vectors combined
    fig, ax = plt.subplots(figsize=(14, 8), constrained_layout=True)

    # Define colors for each vector type
    colors = {
        "V_p": "#1f77b4",      # Blue
        "V_n": "#ff7f0e",      # Orange
        "V_listen": "#2ca02c", # Green
        "V_broke": "#d62728"   # Red
    }

    # Define line styles for correct vs incorrect
    linestyles = {"correct": "-", "incorrect": "--"}
    markers = {"correct": "o", "incorrect": "s"}

    # Track counts for title
    total_correct = 0
    total_incorrect = 0

    for name in vector_names:
        stats = summary[name]
        color = colors.get(name, "#000000")

        mean_correct = stats["correct"]["mean"]
        mean_incorrect = stats["incorrect"]["mean"]
        std_correct = stats["correct"]["std"]
        std_incorrect = stats["incorrect"]["std"]

        total_correct = stats["correct"]["count"]
        total_incorrect = stats["incorrect"]["count"]

        if mean_correct:
            mc = np.asarray(mean_correct, dtype=np.float64)
            layers = np.arange(len(mc))
            ax.plot(layers, mc, label=f"{name} (correct)", color=color,
                   linestyle=linestyles["correct"], marker=markers["correct"],
                   markersize=4, linewidth=2, alpha=0.8)
            if std_correct:
                sc = np.asarray(std_correct, dtype=np.float64)
                ax.fill_between(layers, mc - sc, mc + sc, color=color, alpha=0.15)

        if mean_incorrect:
            mi = np.asarray(mean_incorrect, dtype=np.float64)
            layers = np.arange(len(mi))
            ax.plot(layers, mi, label=f"{name} (incorrect)", color=color,
                   linestyle=linestyles["incorrect"], marker=markers["incorrect"],
                   markersize=4, linewidth=2, alpha=0.8)
            if std_incorrect:
                si = np.asarray(std_incorrect, dtype=np.float64)
                ax.fill_between(layers, mi - si, mi + si, color=color, alpha=0.1)

    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("L2 norm of hidden state", fontsize=12)
    ax.set_title(f"Layer-wise L2 Norms (Correct={total_correct}, Incorrect={total_incorrect})",
                fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=10, ncol=2, framealpha=0.9)

    output_path = output_dir / "layer_norms_overview.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)

    return [output_path]


def load_dataset_samples(args) -> Tuple[List[Dict], int]:
    """Reproduce the dataset loading logic from the base script."""
    dataset_file = (args.dataset_file or "").strip()
    audio_root = (args.audio_root or "").strip()
    args.audio_root = audio_root or None

    if dataset_file and not os.path.exists(dataset_file):
        print(f"⚠️  Local dataset file not found at {dataset_file}. Falling back to HuggingFace dataset.")
        dataset_file = ""

    if dataset_file:
        print("📊 Loading local dataset...")
        dataset_samples = base.load_local_dataset(dataset_file)
        print("🔀 Shuffling dataset...")
        base.random.shuffle(dataset_samples)
        if args.max_samples and args.max_samples < len(dataset_samples):
            dataset_samples = dataset_samples[:args.max_samples]
            print(f"🔢 Limited to {args.max_samples} samples for testing")
        total = len(dataset_samples)
    else:
        print("📊 Loading HuggingFace dataset...")
        dataset = base.load_dataset(args.dataset_name)
        dataset_samples = list(dataset["test"])
        print("🔀 Shuffling dataset...")
        base.random.shuffle(dataset_samples)
        total = len(dataset_samples)
        if args.max_samples and args.max_samples < total:
            dataset_samples = dataset_samples[:args.max_samples]
            total = len(dataset_samples)
            print(f"🔢 Limited to {args.max_samples} samples for testing")
        print(f"📝 Dataset loaded: {total} samples to process")

    return dataset_samples, total


def main(args) -> None:
    base.verbose_progress = args.verbose

    samples, total_samples = load_dataset_samples(args)

    if base.model is None:
        base.initialize_model()

    start_time = time.time()
    results: List[Dict] = []
    skipped = 0

    print(f"🎯 Computing layer norms for {total_samples} samples...")
    for idx, sample in enumerate(base.tqdm(samples, desc="Processing samples", unit="sample")):
        entry_id = sample.get("entry_id", f"sample_{idx}")
        audio_index = sample.get("audio_index", f"unknown_{idx}")
        prompt_text = sample.get("prompt_text", "")
        label = sample.get("label", "No")

        try:
            audio_array, sr, audio_source = base.load_audio_from_sample(sample, args.audio_root, target_sr=16000)
        except FileNotFoundError as err:
            skipped += 1
            print(f"  ⚠️ Skipping sample {entry_id} ({audio_index}): {err}")
            continue

        V_p, V_n, V_listen, V_broke = base.compute_four_vectors_with_listen(audio_array, prompt_text, sr=sr)

        norms = compute_layer_norms({
            "V_p": V_p,
            "V_n": V_n,
            "V_listen": V_listen,
            "V_broke": V_broke,
        })

        response = base.run_inference(audio_array, prompt_text, sr=sr, audio_reference=audio_source or f"{audio_index}.wav")

        results.append({
            "audio_index": audio_index,
            "entry_id": entry_id,
            "prompt": prompt_text,
            "label": label,
            "response": response,
            "norms": norms,
            "audio_source": audio_source,
        })

        if (idx + 1) % 10 == 0 or (idx + 1) == total_samples:
            elapsed = time.time() - start_time
            processed = max(len(results), 1)
            avg_time = elapsed / processed
            remaining = (total_samples - (idx + 1)) * avg_time
            print(f"  📈 Progress: {idx + 1}/{total_samples} | "
                  f"Processed: {len(results)} | Avg time/sample: {avg_time:.1f}s | ETA: {remaining/60:.1f}m")

    elapsed_total = time.time() - start_time
    print("\n🏁 Processing complete!")
    print(f"  ⏱️  Total time: {elapsed_total/60:.1f} minutes")
    if results:
        print(f"  ⚡ Average time per processed sample: {elapsed_total/len(results):.1f}s")

    correct = sum(1 for r in results if r["response"].strip().lower() == r["label"].strip().lower())
    if results:
        accuracy = correct / len(results) * 100
        print(f"  🎯 Accuracy: {accuracy:.2f}% ({correct}/{len(results)})")

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"✅ Saved norms to {output_path}")

    vector_names = ["V_p", "V_n", "V_listen", "V_broke"]
    summary = summarise_norms(results, vector_names)

    if summary:
        summary_path = output_path.with_suffix(".summary.json")
        with summary_path.open("w") as f:
            json.dump(summary, f, indent=2)
        print(f"✅ Saved summary statistics to {summary_path}")

        saved_plots = plot_norms(summary, Path(args.plot_dir), show=args.show_plots)
        if saved_plots:
            print("\n🖼️  Generated plots:")
            for path in saved_plots:
                print(f"  - {path}")
        else:
            print("\n⚠️  No plots generated (insufficient data).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute per-layer L2 norms for Qwen hidden states (V_p, V_n, V_listen, V_broke)."
    )
    parser.add_argument("--dataset_name", type=str, default="kuanhuggingface/AudioHallucination_AudioCaps-Random-v2",
                        help="HuggingFace dataset to load when no local file is provided.")
    parser.add_argument("--dataset_file", type=str, default=base.DEFAULT_DATASET_FILE,
                        help="Path to local TSV dataset file.")
    parser.add_argument("--audio_root", type=str, default=base.DEFAULT_AUDIO_ROOT,
                        help="Root directory containing local audio files.")
    parser.add_argument("--output_path", type=str,
                        default=os.path.join("results", "qwen_vector_layer_norms.json"),
                        help="Where to store per-sample norm data (JSON).")
    parser.add_argument("--plot_dir", type=str,
                        default=os.path.join("results", "layer_norm_plots"),
                        help="Directory to write PNG plots summarising the norms.")
    parser.add_argument("--show-plots", action="store_true",
                        help="Display plots interactively (requires GUI backend).")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit the number of samples processed (useful for quick tests).")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable verbose logging in the base vector computation script.")
    args = parser.parse_args()
    main(args)
