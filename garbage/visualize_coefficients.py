#!/usr/bin/env python3
"""
Visualize optimized basis coefficients across layers.

Creates heatmaps and plots showing how the basis coefficients
(a, b, c, d) vary across different layers.
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 10


def load_optimized_coefficients(json_path: str) -> Dict[int, np.ndarray]:
    """Load optimized basis coefficients for all layers."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    coefficients = {}
    accuracies = {}
    fisher_scores = {}

    for key, value in data.items():
        if key.startswith('layer_'):
            layer_idx = int(key.split('_')[1])
            coeffs = np.array(value['coefficients'], dtype=np.float64)
            coefficients[layer_idx] = coeffs
            accuracies[layer_idx] = value.get('accuracy', 0.0)
            fisher_scores[layer_idx] = value.get('fisher_criterion', 0.0)

    print(f"📂 Loaded coefficients for {len(coefficients)} layers from {json_path}")
    return coefficients, accuracies, fisher_scores


def create_coefficient_heatmap(coefficients: Dict[int, np.ndarray],
                                output_path: Path,
                                vector_names: list = None):
    """
    Create heatmap showing coefficients across all layers.

    Args:
        coefficients: dict mapping layer_idx -> coefficients [3, 4]
        output_path: where to save the plot
        vector_names: names for the 4 vectors (V1, V2, V3, V4)
    """
    if vector_names is None:
        vector_names = ['V_original', 'V_silent', 'V_lowpass', 'V_highpass']

    sorted_layers = sorted(coefficients.keys())
    n_layers = len(sorted_layers)

    # Create one heatmap per basis vector (B1, B2, B3)
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    basis_names = ['B1', 'B2', 'B3']

    for basis_idx in range(3):
        ax = axes[basis_idx]

        # Collect coefficients for this basis across all layers
        # Shape: [n_layers, 4] where columns are [a, b, c, d]
        coeff_matrix = np.zeros((n_layers, 4))

        for i, layer_idx in enumerate(sorted_layers):
            coeff_matrix[i, :] = coefficients[layer_idx][basis_idx, :]

        # Create heatmap
        im = ax.imshow(coeff_matrix.T, aspect='auto', cmap='RdBu_r',
                      vmin=-2, vmax=2, interpolation='nearest')

        # Set labels
        ax.set_yticks(range(4))
        ax.set_yticklabels(vector_names)
        ax.set_ylabel('Vector Components', fontsize=11, fontweight='bold')
        ax.set_title(f'{basis_names[basis_idx]} = {vector_names[0]}*a + {vector_names[1]}*b + {vector_names[2]}*c + {vector_names[3]}*d',
                    fontsize=12, fontweight='bold', pad=10)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.01)
        cbar.set_label('Coefficient Value', fontsize=10)

        # Add grid
        ax.set_xticks(range(0, n_layers, 2))
        ax.set_xticklabels(range(0, n_layers, 2))
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    # Set x-label for bottom plot
    axes[2].set_xlabel('Layer Index', fontsize=11, fontweight='bold')

    plt.suptitle('Optimized Basis Coefficients Across Layers',
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    # Save
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved coefficient heatmap to {output_path}")
    plt.close()


def create_coefficient_line_plots(coefficients: Dict[int, np.ndarray],
                                   output_path: Path,
                                   vector_names: list = None):
    """
    Create line plots showing how each coefficient evolves across layers.
    """
    if vector_names is None:
        vector_names = ['V_original', 'V_silent', 'V_lowpass', 'V_highpass']

    sorted_layers = sorted(coefficients.keys())
    n_layers = len(sorted_layers)

    # Create subplots for each basis vector
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    basis_names = ['B1', 'B2', 'B3']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Blue, Orange, Green, Red

    for basis_idx in range(3):
        ax = axes[basis_idx]

        # Plot each coefficient (a, b, c, d) as a line
        for coeff_idx in range(4):
            values = [coefficients[layer_idx][basis_idx, coeff_idx]
                     for layer_idx in sorted_layers]

            ax.plot(sorted_layers, values,
                   marker='o', markersize=4, linewidth=2,
                   label=vector_names[coeff_idx],
                   color=colors[coeff_idx], alpha=0.8)

        ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.3)
        ax.set_ylabel('Coefficient Value', fontsize=11, fontweight='bold')
        ax.set_title(f'{basis_names[basis_idx]} Coefficients',
                    fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)

    axes[2].set_xlabel('Layer Index', fontsize=11, fontweight='bold')

    plt.suptitle('Evolution of Basis Coefficients Across Layers',
                fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved coefficient line plots to {output_path}")
    plt.close()


def create_constraint_verification_plot(coefficients: Dict[int, np.ndarray],
                                        output_path: Path):
    """
    Verify that constraint a + b + c + d = 0 is satisfied for all layers.
    """
    sorted_layers = sorted(coefficients.keys())

    fig, ax = plt.subplots(figsize=(14, 5))

    basis_names = ['B1', 'B2', 'B3']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

    for basis_idx in range(3):
        sums = [np.sum(coefficients[layer_idx][basis_idx, :])
               for layer_idx in sorted_layers]

        ax.plot(sorted_layers, sums,
               marker='o', markersize=4, linewidth=2,
               label=basis_names[basis_idx],
               color=colors[basis_idx], alpha=0.8)

    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.5,
              label='Target (should be 0)')

    ax.set_xlabel('Layer Index', fontsize=11, fontweight='bold')
    ax.set_ylabel('Sum of Coefficients (a+b+c+d)', fontsize=11, fontweight='bold')
    ax.set_title('Constraint Verification: a + b + c + d = 0',
                fontsize=12, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Add text showing max deviation
    max_deviation = max(abs(np.sum(coefficients[layer_idx][basis_idx, :]))
                       for layer_idx in sorted_layers
                       for basis_idx in range(3))

    ax.text(0.98, 0.98, f'Max deviation: {max_deviation:.2e}',
           transform=ax.transAxes,
           fontsize=10, verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved constraint verification plot to {output_path}")
    plt.close()


def create_accuracy_plot(accuracies: Dict[int, float],
                         fisher_scores: Dict[int, float],
                         output_path: Path):
    """
    Plot LDA accuracy and Fisher criterion across layers.
    """
    sorted_layers = sorted(accuracies.keys())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Plot accuracy
    acc_values = [accuracies[layer_idx] for layer_idx in sorted_layers]
    ax1.plot(sorted_layers, acc_values, marker='o', markersize=5,
            linewidth=2, color='#1f77b4', alpha=0.8)
    ax1.fill_between(sorted_layers, acc_values, alpha=0.3, color='#1f77b4')
    ax1.set_ylabel('LDA Accuracy', fontsize=11, fontweight='bold')
    ax1.set_title('Per-Layer LDA Classification Accuracy',
                 fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0.5, color='red', linestyle='--', linewidth=1, alpha=0.5,
               label='Random baseline (0.5)')
    ax1.legend(loc='best', fontsize=10)

    # Add mean line
    mean_acc = np.mean(acc_values)
    ax1.axhline(y=mean_acc, color='green', linestyle='--', linewidth=2, alpha=0.5,
               label=f'Mean: {mean_acc:.4f}')
    ax1.legend(loc='best', fontsize=10)

    # Plot Fisher criterion
    fisher_values = [fisher_scores[layer_idx] for layer_idx in sorted_layers]
    ax2.plot(sorted_layers, fisher_values, marker='s', markersize=5,
            linewidth=2, color='#ff7f0e', alpha=0.8)
    ax2.fill_between(sorted_layers, fisher_values, alpha=0.3, color='#ff7f0e')
    ax2.set_xlabel('Layer Index', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Fisher Criterion', fontsize=11, fontweight='bold')
    ax2.set_title('Fisher Discriminant Criterion (Higher = Better Separation)',
                 fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Add mean line
    mean_fisher = np.mean(fisher_values)
    ax2.axhline(y=mean_fisher, color='green', linestyle='--', linewidth=2, alpha=0.5,
               label=f'Mean: {mean_fisher:.6f}')
    ax2.legend(loc='best', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved accuracy plot to {output_path}")
    plt.close()


def create_combined_coefficient_heatmap(coefficients: Dict[int, np.ndarray],
                                        output_path: Path,
                                        vector_names: list = None):
    """
    Create a single combined heatmap showing all coefficients.
    Rows: B1_V1, B1_V2, ..., B3_V4 (12 rows)
    Cols: Layers
    """
    if vector_names is None:
        vector_names = ['V_original', 'V_silent', 'V_lowpass', 'V_highpass']

    sorted_layers = sorted(coefficients.keys())
    n_layers = len(sorted_layers)

    # Build coefficient matrix: [12, n_layers]
    # Rows: B1_a, B1_b, B1_c, B1_d, B2_a, ..., B3_d
    coeff_matrix = np.zeros((12, n_layers))
    row_labels = []

    basis_names = ['B1', 'B2', 'B3']

    for basis_idx in range(3):
        for vec_idx in range(4):
            row_idx = basis_idx * 4 + vec_idx
            row_labels.append(f'{basis_names[basis_idx]}_{vector_names[vec_idx]}')

            for col_idx, layer_idx in enumerate(sorted_layers):
                coeff_matrix[row_idx, col_idx] = coefficients[layer_idx][basis_idx, vec_idx]

    # Create heatmap
    fig, ax = plt.subplots(figsize=(16, 8))

    im = ax.imshow(coeff_matrix, aspect='auto', cmap='RdBu_r',
                  vmin=-2, vmax=2, interpolation='nearest')

    # Set labels
    ax.set_yticks(range(12))
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_xticks(range(0, n_layers, 2))
    ax.set_xticklabels(range(0, n_layers, 2))
    ax.set_xlabel('Layer Index', fontsize=11, fontweight='bold')
    ax.set_ylabel('Basis Coefficient', fontsize=11, fontweight='bold')
    ax.set_title('All Basis Coefficients Across Layers',
                fontsize=13, fontweight='bold', pad=15)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.01)
    cbar.set_label('Coefficient Value', fontsize=11)

    # Add grid
    ax.set_xticks(np.arange(n_layers) - 0.5, minor=True)
    ax.set_yticks(np.arange(12) - 0.5, minor=True)
    ax.grid(which='minor', color='white', linestyle='-', linewidth=0.5)

    # Add horizontal lines to separate basis vectors
    for i in [3.5, 7.5]:
        ax.axhline(y=i, color='black', linewidth=2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"💾 Saved combined coefficient heatmap to {output_path}")
    plt.close()


def print_summary(coefficients: Dict[int, np.ndarray],
                  accuracies: Dict[int, float],
                  fisher_scores: Dict[int, float],
                  vector_names: list = None):
    """Print summary statistics of coefficients."""
    if vector_names is None:
        vector_names = ['V_original', 'V_silent', 'V_lowpass', 'V_highpass']

    print("\n" + "="*80)
    print("📊 COEFFICIENT SUMMARY")
    print("="*80)

    sorted_layers = sorted(coefficients.keys())

    # Show best and worst performing layers
    sorted_by_acc = sorted(accuracies.items(), key=lambda x: x[1], reverse=True)

    print("\n🏆 Top 5 layers by LDA accuracy:")
    for i, (layer_idx, acc) in enumerate(sorted_by_acc[:5], 1):
        fisher = fisher_scores[layer_idx]
        print(f"  {i}. Layer {layer_idx}: accuracy={acc:.4f}, Fisher={fisher:.6f}")

    print("\n📉 Bottom 5 layers by LDA accuracy:")
    for i, (layer_idx, acc) in enumerate(sorted_by_acc[-5:], 1):
        fisher = fisher_scores[layer_idx]
        print(f"  {i}. Layer {layer_idx}: accuracy={acc:.4f}, Fisher={fisher:.6f}")

    # Show example coefficients for best layer
    best_layer, best_acc = sorted_by_acc[0]
    coeffs = coefficients[best_layer]

    print(f"\n🔧 Best performing layer ({best_layer}) coefficients:")
    basis_names = ['B1', 'B2', 'B3']
    for i in range(3):
        coeff_str = " ".join([f"{coeffs[i, j]:+.4f}*{vector_names[j]}"
                             for j in range(4)])
        print(f"  {basis_names[i]} = {coeff_str}")
        print(f"     Sum: {np.sum(coeffs[i]):.8f}")


def main(args):
    # Load coefficients
    coefficients, accuracies, fisher_scores = load_optimized_coefficients(args.input_json)

    if not coefficients:
        print("❌ No coefficients found")
        return

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Vector names
    vector_names = ['V_original', 'V_silent', 'V_lowpass', 'V_highpass']

    print("\n" + "="*80)
    print("🎨 GENERATING VISUALIZATIONS")
    print("="*80)

    # Create visualizations
    create_coefficient_heatmap(
        coefficients,
        output_dir / 'coefficient_heatmap.png',
        vector_names
    )

    create_coefficient_line_plots(
        coefficients,
        output_dir / 'coefficient_lines.png',
        vector_names
    )

    create_constraint_verification_plot(
        coefficients,
        output_dir / 'constraint_verification.png'
    )

    create_accuracy_plot(
        accuracies,
        fisher_scores,
        output_dir / 'layer_accuracy.png'
    )

    create_combined_coefficient_heatmap(
        coefficients,
        output_dir / 'coefficient_heatmap_combined.png',
        vector_names
    )

    # Print summary
    print_summary(coefficients, accuracies, fisher_scores, vector_names)

    print("\n" + "="*80)
    print("✅ VISUALIZATION COMPLETE")
    print("="*80)
    print(f"\n📁 All plots saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize optimized basis coefficients"
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default="results/lda_basis_optimized.json",
        help="Path to optimized coefficients JSON file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/coefficient_visualizations",
        help="Directory to save visualization plots"
    )

    args = parser.parse_args()
    main(args)
