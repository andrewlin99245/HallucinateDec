#!/usr/bin/env python3
"""
Geometric Analysis of Hidden State Space

Goal: Study the geometric structure of hidden states to understand how
correct vs incorrect responses are organized in the representation space.

NOT focused on maximizing accuracy - focused on understanding geometry.
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from scipy.linalg import subspace_angles
from scipy.spatial.distance import pdist, squareform
import warnings

warnings.filterwarnings('ignore')

# Set nice plotting defaults
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def load_results(json_path: str) -> List[Dict]:
    """Load basis selection results from JSON file."""
    with open(json_path, 'r') as f:
        results = json.load(f)
    print(f"📂 Loaded {len(results)} samples from {json_path}")
    return results


def load_optimized_coefficients(json_path: str) -> Dict[int, np.ndarray]:
    """Load optimized basis coefficients for all layers."""
    with open(json_path, 'r') as f:
        data = json.load(f)

    coefficients = {}
    for key, value in data.items():
        if key.startswith('layer_'):
            layer_idx = int(key.split('_')[1])
            coeffs = np.array(value['coefficients'], dtype=np.float64)
            coefficients[layer_idx] = coeffs

    print(f"📂 Loaded coefficients for {len(coefficients)} layers")
    return coefficients


def extract_gram_matrices(results: List[Dict], layer_idx: int) -> Tuple[List[np.ndarray], List[int]]:
    """
    Extract Gram matrices and labels for a specific layer.

    Returns:
        grams: list of Gram matrices [4, 4]
        labels: list of labels (1=correct, 0=incorrect)
    """
    grams = []
    labels = []

    for sample in results:
        gram_matrices = sample.get('gram_matrices', {})
        layer_key = f'layer_{layer_idx}'
        gram_data = gram_matrices.get(layer_key)

        if gram_data is None:
            continue

        gram = np.array(gram_data, dtype=np.float64)
        is_correct = (sample['response'].strip().lower() == sample['label'].strip().lower())

        grams.append(gram)
        labels.append(1 if is_correct else 0)

    return grams, labels


def compute_eigenvalues(gram: np.ndarray) -> np.ndarray:
    """Compute eigenvalues of Gram matrix, sorted descending."""
    eigvals = np.linalg.eigvalsh(gram)
    return np.sort(eigvals)[::-1]


def plot_eigenvalue_spectrum(results: List[Dict], output_dir: Path):
    """
    Plot 1: Eigenvalue spectrum across all layers.

    Shows how variance is distributed across dimensions in each layer.
    """
    print("\n📊 Analyzing eigenvalue spectrum across layers...")

    num_layers = len([k for k in results[0]['gram_matrices'].keys() if k.startswith('layer_')])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Collect eigenvalues for each layer
    layer_eigenvalues = {}

    for layer_idx in range(num_layers):
        grams, labels = extract_gram_matrices(results, layer_idx)

        # Average Gram matrix
        avg_gram = np.mean(grams, axis=0)
        eigvals = compute_eigenvalues(avg_gram)
        layer_eigenvalues[layer_idx] = eigvals

        # Plot eigenvalue spectrum for this layer
        ax1.plot(eigvals, alpha=0.5, linewidth=1)

    ax1.set_xlabel('Eigenvalue Index', fontweight='bold')
    ax1.set_ylabel('Eigenvalue Magnitude', fontweight='bold')
    ax1.set_title('Eigenvalue Spectrum Across All Layers', fontweight='bold', fontsize=12)
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)

    # Plot effective rank (intrinsic dimensionality) per layer
    effective_ranks = []
    for layer_idx in range(num_layers):
        eigvals = layer_eigenvalues[layer_idx]
        # Effective rank: (sum λi)^2 / sum(λi^2)
        eff_rank = (np.sum(eigvals) ** 2) / np.sum(eigvals ** 2)
        effective_ranks.append(eff_rank)

    ax2.plot(range(num_layers), effective_ranks, marker='o', linewidth=2, markersize=6)
    ax2.set_xlabel('Layer Index', fontweight='bold')
    ax2.set_ylabel('Effective Rank', fontweight='bold')
    ax2.set_title('Intrinsic Dimensionality per Layer', fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=4, color='r', linestyle='--', alpha=0.5, label='Max possible (4)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'eigenvalue_spectrum.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved eigenvalue spectrum plot")
    plt.close()


def plot_geometric_properties_evolution(results: List[Dict], output_dir: Path):
    """
    Plot 2: Evolution of geometric properties across layers.

    Track: determinant, trace, condition number, eccentricity
    """
    print("\n📊 Analyzing geometric properties evolution...")

    num_layers = len([k for k in results[0]['gram_matrices'].keys() if k.startswith('layer_')])

    determinants = []
    traces = []
    condition_numbers = []
    eccentricities = []

    for layer_idx in range(num_layers):
        grams, labels = extract_gram_matrices(results, layer_idx)
        avg_gram = np.mean(grams, axis=0)

        # Compute properties
        det = np.linalg.det(avg_gram)
        trace = np.trace(avg_gram)
        eigvals = compute_eigenvalues(avg_gram)
        cond_num = eigvals[0] / (eigvals[-1] + 1e-10)
        eccentricity = eigvals[0] / eigvals[1] if eigvals[1] > 1e-10 else 1.0

        determinants.append(det)
        traces.append(trace)
        condition_numbers.append(cond_num)
        eccentricities.append(eccentricity)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Determinant (volume)
    axes[0, 0].plot(range(num_layers), determinants, marker='o', linewidth=2, markersize=5)
    axes[0, 0].set_xlabel('Layer Index', fontweight='bold')
    axes[0, 0].set_ylabel('Determinant', fontweight='bold')
    axes[0, 0].set_title('Volume of Representation Space', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_yscale('log')

    # Plot 2: Trace (total energy)
    axes[0, 1].plot(range(num_layers), traces, marker='s', linewidth=2, markersize=5, color='orange')
    axes[0, 1].set_xlabel('Layer Index', fontweight='bold')
    axes[0, 1].set_ylabel('Trace', fontweight='bold')
    axes[0, 1].set_title('Total Energy (Sum of Squared Norms)', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Condition number (stability)
    axes[1, 0].plot(range(num_layers), condition_numbers, marker='^', linewidth=2, markersize=5, color='green')
    axes[1, 0].set_xlabel('Layer Index', fontweight='bold')
    axes[1, 0].set_ylabel('Condition Number', fontweight='bold')
    axes[1, 0].set_title('Numerical Stability (λ_max / λ_min)', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')

    # Plot 4: Eccentricity (how elongated)
    axes[1, 1].plot(range(num_layers), eccentricities, marker='d', linewidth=2, markersize=5, color='red')
    axes[1, 1].set_xlabel('Layer Index', fontweight='bold')
    axes[1, 1].set_ylabel('Eccentricity', fontweight='bold')
    axes[1, 1].set_title('Space Elongation (λ_1 / λ_2)', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'geometric_properties_evolution.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved geometric properties evolution plot")
    plt.close()


def plot_correct_vs_incorrect_geometry(results: List[Dict], output_dir: Path):
    """
    Plot 3: Compare geometric properties of correct vs incorrect samples.
    """
    print("\n📊 Comparing correct vs incorrect geometry...")

    num_layers = len([k for k in results[0]['gram_matrices'].keys() if k.startswith('layer_')])

    det_correct = []
    det_incorrect = []
    trace_correct = []
    trace_incorrect = []
    frobenius_distance = []

    for layer_idx in range(num_layers):
        grams, labels = extract_gram_matrices(results, layer_idx)

        grams_correct = [g for g, l in zip(grams, labels) if l == 1]
        grams_incorrect = [g for g, l in zip(grams, labels) if l == 0]

        if len(grams_correct) > 0 and len(grams_incorrect) > 0:
            gram_correct_avg = np.mean(grams_correct, axis=0)
            gram_incorrect_avg = np.mean(grams_incorrect, axis=0)

            det_correct.append(np.linalg.det(gram_correct_avg))
            det_incorrect.append(np.linalg.det(gram_incorrect_avg))

            trace_correct.append(np.trace(gram_correct_avg))
            trace_incorrect.append(np.trace(gram_incorrect_avg))

            # Frobenius distance between Gram matrices
            frob_dist = np.linalg.norm(gram_correct_avg - gram_incorrect_avg, 'fro')
            frobenius_distance.append(frob_dist)
        else:
            det_correct.append(0)
            det_incorrect.append(0)
            trace_correct.append(0)
            trace_incorrect.append(0)
            frobenius_distance.append(0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Determinant comparison
    axes[0].plot(range(num_layers), det_correct, marker='o', label='Correct', linewidth=2)
    axes[0].plot(range(num_layers), det_incorrect, marker='s', label='Incorrect', linewidth=2)
    axes[0].set_xlabel('Layer Index', fontweight='bold')
    axes[0].set_ylabel('Determinant', fontweight='bold')
    axes[0].set_title('Volume: Correct vs Incorrect', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')

    # Plot 2: Trace comparison
    axes[1].plot(range(num_layers), trace_correct, marker='o', label='Correct', linewidth=2)
    axes[1].plot(range(num_layers), trace_incorrect, marker='s', label='Incorrect', linewidth=2)
    axes[1].set_xlabel('Layer Index', fontweight='bold')
    axes[1].set_ylabel('Trace', fontweight='bold')
    axes[1].set_title('Energy: Correct vs Incorrect', fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Geometric distance
    axes[2].plot(range(num_layers), frobenius_distance, marker='^', linewidth=2, color='purple')
    axes[2].set_xlabel('Layer Index', fontweight='bold')
    axes[2].set_ylabel('Frobenius Distance', fontweight='bold')
    axes[2].set_title('Geometric Separation (Gram Matrix Distance)', fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    axes[2].fill_between(range(num_layers), frobenius_distance, alpha=0.3, color='purple')

    plt.tight_layout()
    plt.savefig(output_dir / 'correct_vs_incorrect_geometry.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved correct vs incorrect comparison plot")
    plt.close()


def plot_basis_projections_2d(results: List[Dict], coefficients: Dict[int, np.ndarray],
                               output_dir: Path, layers_to_plot: List[int] = None):
    """
    Plot 4: 2D projections onto basis vectors for selected layers.

    Shows how samples distribute in the 3D basis subspace.
    """
    print("\n📊 Creating basis projection visualizations...")

    if layers_to_plot is None:
        # Plot early, middle, late layers
        num_layers = len(coefficients)
        layers_to_plot = [0, num_layers // 3, 2 * num_layers // 3, num_layers - 1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, layer_idx in enumerate(layers_to_plot):
        if idx >= 4:
            break

        grams, labels = extract_gram_matrices(results, layer_idx)
        coeffs = coefficients[layer_idx]

        # Project onto basis
        projections = []
        for gram in grams:
            # Compute basis Gram matrix
            gram_basis = coeffs @ gram @ coeffs.T  # [3, 3]
            # Extract norms as projection magnitudes
            norms = np.sqrt(np.diag(gram_basis))
            projections.append(norms)

        projections = np.array(projections)  # [n_samples, 3]
        labels_array = np.array(labels)

        # Plot 2D projection (first two basis vectors)
        correct_mask = labels_array == 1
        incorrect_mask = labels_array == 0

        axes[idx].scatter(projections[correct_mask, 0], projections[correct_mask, 1],
                         c='blue', alpha=0.6, s=20, label='Correct', edgecolors='none')
        axes[idx].scatter(projections[incorrect_mask, 0], projections[incorrect_mask, 1],
                         c='red', alpha=0.6, s=20, label='Incorrect', edgecolors='none')

        axes[idx].set_xlabel('||B1|| (Basis 1 magnitude)', fontweight='bold')
        axes[idx].set_ylabel('||B2|| (Basis 2 magnitude)', fontweight='bold')
        axes[idx].set_title(f'Layer {layer_idx} - Basis Projection', fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

        # Add silhouette score
        if len(np.unique(labels_array)) > 1:
            sil_score = silhouette_score(projections[:, :2], labels_array)
            axes[idx].text(0.05, 0.95, f'Silhouette: {sil_score:.3f}',
                          transform=axes[idx].transAxes, fontsize=10,
                          verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_dir / 'basis_projections_2d.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved basis projection plots")
    plt.close()


def plot_pca_analysis(results: List[Dict], output_dir: Path, layers_to_plot: List[int] = None):
    """
    Plot 5: PCA analysis showing intrinsic dimensionality.

    Flatten Gram matrices and apply PCA to see effective dimensions.
    """
    print("\n📊 Performing PCA analysis...")

    num_layers = len([k for k in results[0]['gram_matrices'].keys() if k.startswith('layer_')])

    if layers_to_plot is None:
        layers_to_plot = [0, num_layers // 3, 2 * num_layers // 3, num_layers - 1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, layer_idx in enumerate(layers_to_plot):
        if idx >= 4:
            break

        grams, labels = extract_gram_matrices(results, layer_idx)

        # Flatten Gram matrices
        grams_flat = np.array([g.flatten() for g in grams])  # [n_samples, 16]
        labels_array = np.array(labels)

        # Apply PCA
        pca = PCA(n_components=2)
        grams_pca = pca.fit_transform(grams_flat)

        # Plot
        correct_mask = labels_array == 1
        incorrect_mask = labels_array == 0

        axes[idx].scatter(grams_pca[correct_mask, 0], grams_pca[correct_mask, 1],
                         c='blue', alpha=0.6, s=20, label='Correct', edgecolors='none')
        axes[idx].scatter(grams_pca[incorrect_mask, 0], grams_pca[incorrect_mask, 1],
                         c='red', alpha=0.6, s=20, label='Incorrect', edgecolors='none')

        var_explained = pca.explained_variance_ratio_
        axes[idx].set_xlabel(f'PC1 ({var_explained[0]*100:.1f}% var)', fontweight='bold')
        axes[idx].set_ylabel(f'PC2 ({var_explained[1]*100:.1f}% var)', fontweight='bold')
        axes[idx].set_title(f'Layer {layer_idx} - PCA of Gram Matrices', fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

        # Add total variance explained
        total_var = np.sum(var_explained)
        axes[idx].text(0.05, 0.95, f'Total var: {total_var*100:.1f}%',
                      transform=axes[idx].transAxes, fontsize=10,
                      verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_dir / 'pca_analysis.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved PCA analysis plots")
    plt.close()


def plot_tsne_visualization(results: List[Dict], output_dir: Path, layers_to_plot: List[int] = None):
    """
    Plot 6: t-SNE visualization for selected layers.

    Non-linear dimensionality reduction to reveal clustering.
    """
    print("\n📊 Creating t-SNE visualizations (this may take a while)...")

    num_layers = len([k for k in results[0]['gram_matrices'].keys() if k.startswith('layer_')])

    if layers_to_plot is None:
        layers_to_plot = [0, num_layers // 3, 2 * num_layers // 3, num_layers - 1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()

    for idx, layer_idx in enumerate(layers_to_plot):
        if idx >= 4:
            break

        print(f"  Processing layer {layer_idx}...")
        grams, labels = extract_gram_matrices(results, layer_idx)

        # Flatten Gram matrices
        grams_flat = np.array([g.flatten() for g in grams])
        labels_array = np.array(labels)

        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        grams_tsne = tsne.fit_transform(grams_flat)

        # Plot
        correct_mask = labels_array == 1
        incorrect_mask = labels_array == 0

        axes[idx].scatter(grams_tsne[correct_mask, 0], grams_tsne[correct_mask, 1],
                         c='blue', alpha=0.6, s=20, label='Correct', edgecolors='none')
        axes[idx].scatter(grams_tsne[incorrect_mask, 0], grams_tsne[incorrect_mask, 1],
                         c='red', alpha=0.6, s=20, label='Incorrect', edgecolors='none')

        axes[idx].set_xlabel('t-SNE Dimension 1', fontweight='bold')
        axes[idx].set_ylabel('t-SNE Dimension 2', fontweight='bold')
        axes[idx].set_title(f'Layer {layer_idx} - t-SNE Embedding', fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'tsne_visualization.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved t-SNE visualizations")
    plt.close()


def plot_subspace_analysis(results: List[Dict], output_dir: Path):
    """
    Plot 7: Subspace angles between correct and incorrect samples.

    Measures how different the subspaces are geometrically.
    """
    print("\n📊 Analyzing subspace differences...")

    num_layers = len([k for k in results[0]['gram_matrices'].keys() if k.startswith('layer_')])

    angles_data = {
        'angle_1': [],
        'angle_2': [],
        'angle_3': [],
        'mean_angle': []
    }

    for layer_idx in range(num_layers):
        grams, labels = extract_gram_matrices(results, layer_idx)

        grams_correct = [g.flatten() for g, l in zip(grams, labels) if l == 1]
        grams_incorrect = [g.flatten() for g, l in zip(grams, labels) if l == 0]

        if len(grams_correct) < 4 or len(grams_incorrect) < 4:
            angles_data['angle_1'].append(0)
            angles_data['angle_2'].append(0)
            angles_data['angle_3'].append(0)
            angles_data['mean_angle'].append(0)
            continue

        # Get principal components (top 3 directions)
        pca_correct = PCA(n_components=3).fit(grams_correct)
        pca_incorrect = PCA(n_components=3).fit(grams_incorrect)

        U_correct = pca_correct.components_.T  # [16, 3]
        U_incorrect = pca_incorrect.components_.T  # [16, 3]

        # Compute principal angles
        angles = subspace_angles(U_correct, U_incorrect)

        angles_data['angle_1'].append(np.rad2deg(angles[0]))
        angles_data['angle_2'].append(np.rad2deg(angles[1]))
        angles_data['angle_3'].append(np.rad2deg(angles[2]))
        angles_data['mean_angle'].append(np.rad2deg(np.mean(angles)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Plot all angles
    ax1.plot(range(num_layers), angles_data['angle_1'], marker='o', label='1st Principal Angle', linewidth=2)
    ax1.plot(range(num_layers), angles_data['angle_2'], marker='s', label='2nd Principal Angle', linewidth=2)
    ax1.plot(range(num_layers), angles_data['angle_3'], marker='^', label='3rd Principal Angle', linewidth=2)
    ax1.set_xlabel('Layer Index', fontweight='bold')
    ax1.set_ylabel('Angle (degrees)', fontweight='bold')
    ax1.set_title('Principal Angles: Correct vs Incorrect Subspaces', fontweight='bold', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=90, color='r', linestyle='--', alpha=0.3, label='Orthogonal (90°)')

    # Plot mean angle
    ax2.plot(range(num_layers), angles_data['mean_angle'], marker='d', linewidth=2, color='purple')
    ax2.fill_between(range(num_layers), angles_data['mean_angle'], alpha=0.3, color='purple')
    ax2.set_xlabel('Layer Index', fontweight='bold')
    ax2.set_ylabel('Mean Angle (degrees)', fontweight='bold')
    ax2.set_title('Average Subspace Separation', fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=90, color='r', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'subspace_analysis.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved subspace analysis plot")
    plt.close()


def plot_layer_similarity_heatmap(results: List[Dict], output_dir: Path):
    """
    Plot 8: Heatmap showing similarity between layers.

    Measures how representations change across depth.
    """
    print("\n📊 Computing layer similarity matrix...")

    num_layers = len([k for k in results[0]['gram_matrices'].keys() if k.startswith('layer_')])

    # Compute average Gram matrix for each layer
    avg_grams = []
    for layer_idx in range(num_layers):
        grams, _ = extract_gram_matrices(results, layer_idx)
        avg_gram = np.mean(grams, axis=0)
        avg_grams.append(avg_gram.flatten())

    avg_grams = np.array(avg_grams)  # [num_layers, 16]

    # Compute pairwise cosine similarity between layers
    from sklearn.metrics.pairwise import cosine_similarity
    similarity_matrix = cosine_similarity(avg_grams)

    fig, ax = plt.subplots(figsize=(12, 10))

    im = ax.imshow(similarity_matrix, cmap='RdYlBu_r', aspect='auto', vmin=0, vmax=1)

    ax.set_xlabel('Layer Index', fontweight='bold', fontsize=12)
    ax.set_ylabel('Layer Index', fontweight='bold', fontsize=12)
    ax.set_title('Layer Similarity (Cosine Similarity of Avg Gram Matrices)',
                fontweight='bold', fontsize=13)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Cosine Similarity', fontweight='bold', fontsize=11)

    # Add grid
    ax.set_xticks(range(0, num_layers, 4))
    ax.set_yticks(range(0, num_layers, 4))
    ax.grid(True, color='white', linewidth=0.5, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'layer_similarity_heatmap.png', dpi=150, bbox_inches='tight')
    print(f"  ✅ Saved layer similarity heatmap")
    plt.close()


def create_summary_report(results: List[Dict], coefficients: Dict[int, np.ndarray], output_dir: Path):
    """
    Create a text summary of key geometric findings.
    """
    print("\n📝 Generating summary report...")

    num_layers = len(coefficients)

    report = []
    report.append("="*80)
    report.append("GEOMETRIC ANALYSIS SUMMARY")
    report.append("="*80)
    report.append("")

    # Overall statistics
    total_samples = len(results)
    correct_samples = sum(1 for r in results if r['response'].strip().lower() == r['label'].strip().lower())
    incorrect_samples = total_samples - correct_samples

    report.append(f"Dataset: {total_samples} samples ({correct_samples} correct, {incorrect_samples} incorrect)")
    report.append(f"Layers analyzed: {num_layers}")
    report.append("")

    # Find layer with maximum geometric separation
    max_sep_layer = 0
    max_sep_dist = 0

    for layer_idx in range(num_layers):
        grams, labels = extract_gram_matrices(results, layer_idx)
        grams_correct = [g for g, l in zip(grams, labels) if l == 1]
        grams_incorrect = [g for g, l in zip(grams, labels) if l == 0]

        if len(grams_correct) > 0 and len(grams_incorrect) > 0:
            gram_correct_avg = np.mean(grams_correct, axis=0)
            gram_incorrect_avg = np.mean(grams_incorrect, axis=0)
            dist = np.linalg.norm(gram_correct_avg - gram_incorrect_avg, 'fro')

            if dist > max_sep_dist:
                max_sep_dist = dist
                max_sep_layer = layer_idx

    report.append("KEY FINDINGS:")
    report.append("")
    report.append(f"1. Maximum geometric separation occurs at Layer {max_sep_layer}")
    report.append(f"   Frobenius distance: {max_sep_dist:.4f}")
    report.append("")

    # Intrinsic dimensionality
    report.append("2. Intrinsic Dimensionality (Effective Rank):")
    for layer_idx in [0, num_layers//4, num_layers//2, 3*num_layers//4, num_layers-1]:
        grams, _ = extract_gram_matrices(results, layer_idx)
        avg_gram = np.mean(grams, axis=0)
        eigvals = compute_eigenvalues(avg_gram)
        eff_rank = (np.sum(eigvals) ** 2) / np.sum(eigvals ** 2)
        report.append(f"   Layer {layer_idx:2d}: {eff_rank:.2f} / 4.0 ({eff_rank/4*100:.1f}%)")
    report.append("")

    # Basis interpretation
    report.append("3. Basis Vector Interpretation:")
    report.append("   B1 = a1*V_original + b1*V_silent + c1*V_lowpass + d1*V_highpass")
    report.append("   B2 = a2*V_original + b2*V_silent + c2*V_lowpass + d2*V_highpass")
    report.append("   B3 = a3*V_original + b3*V_silent + c3*V_lowpass + d3*V_highpass")
    report.append("")
    example_layer = num_layers // 2
    coeffs = coefficients[example_layer]
    report.append(f"   Example (Layer {example_layer}):")
    for i, (b_name, coeff_row) in enumerate(zip(['B1', 'B2', 'B3'], coeffs)):
        report.append(f"   {b_name} = [{coeff_row[0]:+.3f}, {coeff_row[1]:+.3f}, {coeff_row[2]:+.3f}, {coeff_row[3]:+.3f}]")
    report.append("")

    report.append("="*80)
    report.append("All visualizations saved to: {}".format(output_dir))
    report.append("="*80)

    # Save report
    report_text = "\n".join(report)
    print(report_text)

    with open(output_dir / 'analysis_summary.txt', 'w') as f:
        f.write(report_text)

    print(f"\n💾 Saved summary report to {output_dir / 'analysis_summary.txt'}")


def main(args):
    # Load data
    results = load_results(args.input_json)
    coefficients = load_optimized_coefficients(args.coefficients_json)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*80)
    print("🔬 GEOMETRIC ANALYSIS OF HIDDEN STATE SPACE")
    print("="*80)

    # Run all analyses
    plot_eigenvalue_spectrum(results, output_dir)
    plot_geometric_properties_evolution(results, output_dir)
    plot_correct_vs_incorrect_geometry(results, output_dir)
    plot_basis_projections_2d(results, coefficients, output_dir)
    plot_pca_analysis(results, output_dir)
    plot_tsne_visualization(results, output_dir)
    plot_subspace_analysis(results, output_dir)
    plot_layer_similarity_heatmap(results, output_dir)

    # Generate summary
    create_summary_report(results, coefficients, output_dir)

    print("\n" + "="*80)
    print("✅ GEOMETRIC ANALYSIS COMPLETE")
    print("="*80)
    print(f"\n📁 All results saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Geometric analysis of hidden state space structure"
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default="results/basis_selection_results.json",
        help="Path to basis_selection.py output JSON file"
    )
    parser.add_argument(
        "--coefficients_json",
        type=str,
        default="results/lda_basis_optimized_with_norms.json",
        help="Path to optimized coefficients JSON file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/geometric_analysis",
        help="Directory to save all visualizations"
    )

    args = parser.parse_args()
    main(args)
