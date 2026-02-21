#!/usr/bin/env python3
"""
Plot four configurations together using the same visualization style as the original:
1. attention_dataset_results/none
2. attention_dataset_results/conventional
3. attention_dataset_results/focused
4. attention_dataset_results_prefix/none

Creates the same visualizations as the original script but with all four overlaid together.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import os

def load_results(file_path):
    """Load aggregate attention metrics from JSON file"""
    with open(file_path, 'r') as f:
        return json.load(f)

def extract_metrics(results, steering_method="none"):
    """Extract metrics for a specific steering method"""
    method_data = results[steering_method]

    layers = list(range(32))
    prop_to_audio = [method_data[f"layer_{i}"]["proportion_to_audio_mean"] for i in layers]
    prop_to_text = [method_data[f"layer_{i}"]["proportion_to_text_mean"] for i in layers]
    audio_to_audio = [method_data[f"layer_{i}"]["audio_to_audio_mean"] for i in layers]
    audio_to_text = [method_data[f"layer_{i}"]["audio_to_text_mean"] for i in layers]
    text_to_audio = [method_data[f"layer_{i}"]["text_to_audio_mean"] for i in layers]
    text_to_text = [method_data[f"layer_{i}"]["text_to_text_mean"] for i in layers]

    return {
        'layers': layers,
        'prop_to_audio': prop_to_audio,
        'prop_to_text': prop_to_text,
        'audio_to_audio': audio_to_audio,
        'audio_to_text': audio_to_text,
        'text_to_audio': text_to_audio,
        'text_to_text': text_to_text
    }

def main():
    # Load result files
    results_path = "/home/andrew99245/HallucinateDec/attention_dataset_results/aggregate_attention_metrics.json"
    results_prefix_path = "/home/andrew99245/HallucinateDec/attention_dataset_results_prefix/aggregate_attention_metrics.json"

    results = load_results(results_path)
    results_prefix = load_results(results_prefix_path)

    # Create output directory
    output_dir = "attention_comparison_plots"
    os.makedirs(output_dir, exist_ok=True)

    # Extract metrics for three methods from attention_dataset_results
    metrics_none = extract_metrics(results, "none")
    metrics_conventional = extract_metrics(results, "conventional")
    metrics_focused = extract_metrics(results, "focused")

    # Extract metrics for none method from attention_dataset_results_prefix
    metrics_none_prefix = extract_metrics(results_prefix, "none")

    layers = metrics_none['layers']

    # Define colors for the four configurations
    colors = {
        'none': '#FF6B6B',
        'conventional': '#4ECDC4',
        'focused': '#95E1D3',
        'none_prefix': '#FFA500'
    }

    # ==================== Figure 1: Proportion to audio/text comparison ====================
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(layers, metrics_none['prop_to_audio'], 'o-', linewidth=2.5, markersize=6,
            label='results (none)', color=colors['none'], alpha=0.8)
    ax.plot(layers, metrics_conventional['prop_to_audio'], 's-', linewidth=2.5, markersize=6,
            label='results (conventional)', color=colors['conventional'], alpha=0.8)
    ax.plot(layers, metrics_focused['prop_to_audio'], '^-', linewidth=2.5, markersize=6,
            label='results (focused)', color=colors['focused'], alpha=0.8)
    ax.plot(layers, metrics_none_prefix['prop_to_audio'], 'd-', linewidth=2.5, markersize=6,
            label='results_prefix (none)', color=colors['none_prefix'], alpha=0.8)

    ax.set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Proportion of Attention', fontsize=12, fontweight='bold')
    ax.set_title('Attention to Audio Tokens: Four Configurations Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(f"{output_dir}/01_proportion_to_audio.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/01_proportion_to_audio.png")
    plt.close()

    # ==================== Figure 2: Cross-modal attention (text to audio) comparison ====================
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(layers, metrics_none['text_to_audio'], 'o-', linewidth=2.5, markersize=6,
            label='results (none)', color=colors['none'], alpha=0.8)
    ax.plot(layers, metrics_conventional['text_to_audio'], 's-', linewidth=2.5, markersize=6,
            label='results (conventional)', color=colors['conventional'], alpha=0.8)
    ax.plot(layers, metrics_focused['text_to_audio'], '^-', linewidth=2.5, markersize=6,
            label='results (focused)', color=colors['focused'], alpha=0.8)
    ax.plot(layers, metrics_none_prefix['text_to_audio'], 'd-', linewidth=2.5, markersize=6,
            label='results_prefix (none)', color=colors['none_prefix'], alpha=0.8)

    ax.set_xlabel('Layer Index', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Attention Weight', fontsize=12, fontweight='bold')
    ax.set_title('Cross-Modal Attention (Text→Audio): Four Configurations Comparison', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/02_text_to_audio.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/02_text_to_audio.png")
    plt.close()

    # ==================== Figure 3: Attention type breakdown (stacked bars) ====================
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('Attention Type Breakdown: Four Configurations\n(results: none/conventional/focused, results_prefix: none)',
                 fontsize=16, fontweight='bold', y=0.995)

    configs = [
        (metrics_none, 'results (none)', colors['none'], axes[0, 0]),
        (metrics_conventional, 'results (conventional)', colors['conventional'], axes[0, 1]),
        (metrics_focused, 'results (focused)', colors['focused'], axes[1, 0]),
        (metrics_none_prefix, 'results_prefix (none)', colors['none_prefix'], axes[1, 1])
    ]

    for metrics, title, color, ax in configs:
        x = np.arange(len(layers))
        width = 0.6

        audio_to_audio = metrics['audio_to_audio']
        audio_to_text = metrics['audio_to_text']
        text_to_audio = metrics['text_to_audio']
        text_to_text = metrics['text_to_text']

        ax.bar(x, audio_to_audio, width, label='Audio→Audio', color='#FF6B6B', alpha=0.8)
        ax.bar(x, audio_to_text, width, bottom=audio_to_audio, label='Audio→Text', color='#FFA500', alpha=0.8)

        bottom = np.array(audio_to_audio) + np.array(audio_to_text)
        ax.bar(x, text_to_audio, width, bottom=bottom, label='Text→Audio', color='#4ECDC4', alpha=0.8)

        bottom = bottom + np.array(text_to_audio)
        ax.bar(x, text_to_text, width, bottom=bottom, label='Text→Text', color='#45B7D1', alpha=0.8)

        ax.set_xlabel('Layer Index', fontsize=11, fontweight='bold')
        ax.set_ylabel('Mean Attention Weight', fontsize=11, fontweight='bold')
        ax.set_title(f'{title}', fontsize=12, fontweight='bold')
        ax.set_xticks(x[::4])
        ax.set_xticklabels(layers[::4])
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=10, loc='upper left')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/03_attention_type_breakdown.png", dpi=150, bbox_inches='tight')
    print(f"✅ Saved: {output_dir}/03_attention_type_breakdown.png")
    plt.close()

    print(f"\n✅ All plots saved to {output_dir}/")
    print("\nGenerated visualizations:")
    print("  1. 01_proportion_to_audio.png - Proportion of attention to audio tokens")
    print("  2. 02_text_to_audio.png - Cross-modal attention (text attending to audio)")
    print("  3. 03_attention_type_breakdown.png - Stacked bar charts showing all 4 attention types")

if __name__ == "__main__":
    main()
