#!/usr/bin/env python3
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_results(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")
    with path.open("r") as f:
        return json.load(f)


def normalize_label(value: str) -> str:
    return (value or "").strip().lower()


def split_by_correctness(samples: List[dict]) -> Tuple[Dict[str, List[List[float]]], Dict[str, List[List[float]]]]:
    correct: Dict[str, List[List[float]]] = {}
    incorrect: Dict[str, List[List[float]]] = {}

    for sample in samples:
        response = normalize_label(sample.get("response", ""))
        label = normalize_label(sample.get("label", ""))
        is_correct = response and label and response == label

        cosine_pairs = sample.get("cosine_pairs") or {}
        for pair_name, values in cosine_pairs.items():
            if not isinstance(values, list):
                continue
            target = correct if is_correct else incorrect
            target.setdefault(pair_name, []).append(values)

    return correct, incorrect


def compute_means(data: Dict[str, List[List[float]]]) -> Dict[str, np.ndarray]:
    means: Dict[str, np.ndarray] = {}
    for pair_name, rows in data.items():
        arr = np.asarray(rows, dtype=np.float64)
        if arr.size == 0:
            continue
        means[pair_name] = np.mean(arr, axis=0)
    return means


def compute_variances(data: Dict[str, List[List[float]]]) -> Dict[str, np.ndarray]:
    variances: Dict[str, np.ndarray] = {}
    for pair_name, rows in data.items():
        arr = np.asarray(rows, dtype=np.float64)
        if arr.shape[0] < 2:
            continue
        variances[pair_name] = np.var(arr, axis=0, ddof=1)
    return variances


def compute_effect_sizes(
    means_correct: Dict[str, np.ndarray],
    variances_correct: Dict[str, np.ndarray],
    counts_correct: Dict[str, int],
    means_incorrect: Dict[str, np.ndarray],
    variances_incorrect: Dict[str, np.ndarray],
    counts_incorrect: Dict[str, int],
) -> Dict[str, np.ndarray]:
    effect_sizes: Dict[str, np.ndarray] = {}
    for pair_name, mean_corr in means_correct.items():
        mean_incorr = means_incorrect.get(pair_name)
        var_corr = variances_correct.get(pair_name)
        var_incorr = variances_incorrect.get(pair_name)
        n_corr = counts_correct.get(pair_name, 0)
        n_incorr = counts_incorrect.get(pair_name, 0)

        if mean_incorr is None or var_corr is None or var_incorr is None:
            continue
        if n_corr < 2 or n_incorr < 2:
            continue

        pooled_var = ((n_corr - 1) * var_corr + (n_incorr - 1) * var_incorr) / (n_corr + n_incorr - 2)
        pooled_std = np.sqrt(np.maximum(pooled_var, 1e-12))
        effect_sizes[pair_name] = (mean_corr - mean_incorr) / pooled_std

    return effect_sizes


def import_matplotlib(enable_show: bool):
    try:
        import matplotlib
        if "matplotlib.pyplot" in sys.modules:
            import matplotlib.pyplot as plt  # type: ignore
            return matplotlib, plt
        if not enable_show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
        return matplotlib, plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib. Install it with `pip install matplotlib`."
        ) from exc


def sanitize_filename(name: str) -> str:
    safe_chars = []
    for ch in name:
        if ch.isalnum() or ch in ("_", "-", "."):
            safe_chars.append(ch)
        else:
            safe_chars.append("_")
    return "".join(safe_chars)


def generate_plots(
    pair_names: List[str],
    means_correct: Dict[str, np.ndarray],
    means_incorrect: Dict[str, np.ndarray],
    variances_correct: Dict[str, np.ndarray],
    variances_incorrect: Dict[str, np.ndarray],
    counts_correct: Dict[str, int],
    counts_incorrect: Dict[str, int],
    effect_sizes: Dict[str, np.ndarray],
    output_dir: Path,
    show: bool,
) -> List[Path]:
    _, plt = import_matplotlib(show)

    if not show:
        plt.ioff()

    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: List[Path] = []
    figures = []

    for pair_name in pair_names:
        mean_corr = means_correct[pair_name]
        mean_incorr = means_incorrect.get(pair_name)
        if mean_incorr is None:
            continue

        layer_indices = np.arange(len(mean_corr))
        std_corr = None
        std_incorr = None
        if pair_name in variances_correct:
            std_corr = np.sqrt(np.maximum(variances_correct[pair_name], 0))
        if pair_name in variances_incorrect:
            std_incorr = np.sqrt(np.maximum(variances_incorrect[pair_name], 0))

        has_effect_sizes = pair_name in effect_sizes

        if has_effect_sizes:
            fig, (ax_mean, ax_effect) = plt.subplots(
                2,
                1,
                figsize=(10, 6),
                sharex=True,
                height_ratios=[3, 2],
                constrained_layout=True,
            )
        else:
            fig, ax_mean = plt.subplots(
                1,
                1,
                figsize=(10, 4),
                constrained_layout=True,
            )
            ax_effect = None

        ax_mean.set_title(
            f"{pair_name} (samples: correct={counts_correct.get(pair_name, 0)}, "
            f"incorrect={counts_incorrect.get(pair_name, 0)})"
        )
        ax_mean.plot(layer_indices, mean_corr, label="Correct mean", color="#1f77b4", marker="o")
        ax_mean.plot(layer_indices, mean_incorr, label="Incorrect mean", color="#ff7f0e", marker="o")

        if std_corr is not None:
            ax_mean.fill_between(
                layer_indices,
                mean_corr - std_corr,
                mean_corr + std_corr,
                color="#1f77b4",
                alpha=0.2,
                label="Correct ±1σ" if std_incorr is None else None,
            )
        if std_incorr is not None:
            ax_mean.fill_between(
                layer_indices,
                mean_incorr - std_incorr,
                mean_incorr + std_incorr,
                color="#ff7f0e",
                alpha=0.2,
                label="Incorrect ±1σ" if std_corr is None else None,
            )

        ax_mean.set_ylabel("Mean cosine similarity")
        ax_mean.grid(True, which="both", alpha=0.3)
        ax_mean.legend()

        if ax_effect is not None:
            es = effect_sizes[pair_name]
            ax_effect.axhline(0.0, color="black", linewidth=1, linestyle="--", alpha=0.6)
            ax_effect.plot(layer_indices, es, color="#d62728", marker="s", label="Cohen's d")
            ax_effect.set_ylabel("Effect size (d)")
            ax_effect.set_xlabel("Layer")
            ax_effect.legend()
            ax_effect.grid(True, which="both", alpha=0.3)
        else:
            ax_mean.set_xlabel("Layer")

        safe_name = sanitize_filename(pair_name)
        output_path = output_dir / f"{safe_name}.png"
        fig.savefig(output_path, dpi=150)
        saved_paths.append(output_path)

        if show:
            figures.append(fig)
        else:
            plt.close(fig)

    if show and figures:
        plt.show()
        for fig in figures:
            plt.close(fig)

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse cosine similarities by correctness across layers."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results") / "qwen_vector_comparison_listen_results.json",
        help="Path to inference results JSON file.",
    )
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Optional subset of cosine pair names to include (e.g., V_p|V_listen).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Number of layers to display for strongest absolute effect sizes per pair.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate plots comparing cosine similarities (and effect sizes when available).",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("results") / "cosine_plots",
        help="Directory to save generated plots.",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots interactively in addition to saving them (requires GUI backend).",
    )
    args = parser.parse_args()

    samples = load_results(args.input)
    correct, incorrect = split_by_correctness(samples)

    if not correct or not incorrect:
        raise ValueError("Insufficient data: need both correct and incorrect samples to compute stats.")

    if args.pairs:
        allowed = set(args.pairs)
        correct = {k: v for k, v in correct.items() if k in allowed}
        incorrect = {k: v for k, v in incorrect.items() if k in allowed}
        if not correct:
            raise ValueError("No cosine pairs remaining after filtering by --pairs.")

    counts_correct = {pair: len(rows) for pair, rows in correct.items()}
    counts_incorrect = {pair: len(rows) for pair, rows in incorrect.items()}

    means_correct = compute_means(correct)
    means_incorrect = compute_means(incorrect)
    variances_correct = compute_variances(correct)
    variances_incorrect = compute_variances(incorrect)

    effect_sizes = compute_effect_sizes(
        means_correct,
        variances_correct,
        counts_correct,
        means_incorrect,
        variances_incorrect,
        counts_incorrect,
    )

    pair_names = sorted(means_correct.keys())
    for pair_name in pair_names:
        mean_corr = means_correct[pair_name]
        mean_incorr = means_incorrect.get(pair_name)
        if mean_incorr is None:
            continue

        print(f"\n=== {pair_name} ===")
        print(f"  Samples -> correct: {counts_correct.get(pair_name, 0)}, incorrect: {counts_incorrect.get(pair_name, 0)}")
        print("  Layer  | mean_correct | mean_incorrect | delta")
        print("  ------ | ------------ | -------------- | ------")
        for layer_idx in range(len(mean_corr)):
            corr_val = mean_corr[layer_idx]
            incorr_val = mean_incorr[layer_idx]
            delta = corr_val - incorr_val
            print(f"  {layer_idx:4d}  | {corr_val:12.4f} | {incorr_val:14.4f} | {delta:6.4f}")

        es = effect_sizes.get(pair_name)
        if es is not None:
            print("\n  Effect sizes (Cohen's d):")
            top_k = min(args.top, len(es))
            top_indices = np.argsort(np.abs(es))[-top_k:][::-1]
            print("    Layer | d")
            print("    ------|---------")
            for layer_idx in top_indices:
                print(f"    {layer_idx:4d} | {es[layer_idx]: .4f}")

    if args.plot:
        saved = generate_plots(
            pair_names,
            means_correct,
            means_incorrect,
            variances_correct,
            variances_incorrect,
            counts_correct,
            counts_incorrect,
            effect_sizes,
            args.plot_dir,
            args.show_plots,
        )
        if saved:
            print("\nGenerated plot files:")
            for path in saved:
                print(f"  {path}")
        else:
            print("\nNo plots generated.")


if __name__ == "__main__":
    main()
