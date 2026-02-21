#!/usr/bin/env python3
"""
Gradient-based LDA basis selection from Gram matrices.

Given vectors V1, V2, V3, V4, find optimal basis vectors:
    B_i = a_i*V1 + b_i*V2 + c_i*V3 + d_i*V4
where a_i + b_i + c_i + d_i = 0 for i=1,2,3

Use gradient-based optimization to maximize Fisher's LDA criterion
for separability between correct and incorrect responses.
"""

import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')


def load_results(json_path: str) -> List[Dict]:
    """Load basis selection results from JSON file."""
    with open(json_path, 'r') as f:
        results = json.load(f)
    print(f"📂 Loaded {len(results)} samples from {json_path}")
    return results


def extract_gram_matrix_for_layer(sample: Dict, layer_idx: int) -> np.ndarray:
    """
    Extract the Gram matrix for a specific layer from a sample.

    Returns:
        Gram matrix as numpy array of shape [4, 4]
    """
    gram_matrices = sample.get('gram_matrices', {})
    layer_key = f'layer_{layer_idx}'
    gram_data = gram_matrices.get(layer_key)

    if gram_data is None:
        raise ValueError(f"Layer {layer_idx} not found in sample {sample.get('entry_id')}")

    return np.array(gram_data, dtype=np.float64)


def load_layer_data(results: List[Dict], layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load all Gram matrices and labels for a specific layer.

    Returns:
        grams: tensor of shape [n_samples, 4, 4]
        labels: tensor of shape [n_samples] (1 for correct, 0 for incorrect)
    """
    grams_list = []
    labels_list = []

    for sample in results:
        try:
            gram = extract_gram_matrix_for_layer(sample, layer_idx)
            is_correct = (sample['response'].strip().lower() == sample['label'].strip().lower())
            label = 1 if is_correct else 0

            grams_list.append(gram)
            labels_list.append(label)
        except (ValueError, KeyError):
            continue

    if not grams_list:
        return torch.empty((0, 4, 4)), torch.empty((0,))

    grams = torch.tensor(np.array(grams_list), dtype=torch.float32)
    labels = torch.tensor(np.array(labels_list), dtype=torch.long)

    return grams, labels


class BasisCoefficients(nn.Module):
    """
    Learnable basis coefficients with constraint a + b + c + d = 0.

    Parameterization: Store [a, b, c] and compute d = -(a + b + c)
    This automatically satisfies the constraint.
    """
    def __init__(self, n_basis: int = 3):
        super().__init__()
        self.n_basis = n_basis

        # Initialize with simple differences
        # B1 = V1 - V2 -> [1, -1, 0]
        # B2 = V2 - V3 -> [0, 1, -1]
        # B3 = V3 - V4 -> [0, 0, 1] (then d = -1)
        init_params = torch.tensor([
            [1.0, -1.0, 0.0],
            [0.0, 1.0, -1.0],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32)

        # Learnable parameters: [n_basis, 3]
        self.params = nn.Parameter(init_params)

    def forward(self) -> torch.Tensor:
        """
        Returns:
            Coefficient matrix of shape [n_basis, 4] where each row sums to 0
        """
        # Compute d = -(a + b + c)
        d = -torch.sum(self.params, dim=1, keepdim=True)  # [n_basis, 1]

        # Concatenate [a, b, c, d]
        coeffs = torch.cat([self.params, d], dim=1)  # [n_basis, 4]

        return coeffs


def compute_pairwise_cosines_and_norms_batch(grams: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise cosine similarities and norms for a batch of Gram matrices.

    Args:
        grams: tensor of shape [batch_size, 4, 4]
        coeffs: tensor of shape [n_basis, 4] (typically [3, 4])

    Returns:
        Features of shape [batch_size, 6]
        Features: [cos(B1, B2), cos(B1, B3), cos(B2, B3), ||B1||, ||B2||, ||B3||]
    """
    batch_size = grams.shape[0]
    n_basis = coeffs.shape[0]

    # Compute new Gram matrix: G_new = coeffs @ G @ coeffs^T
    # grams: [batch_size, 4, 4]
    # coeffs: [n_basis, 4]

    # For each sample: G_new = coeffs @ G @ coeffs^T
    # Expand dims for batch matrix multiplication
    coeffs_expanded = coeffs.unsqueeze(0).expand(batch_size, -1, -1)  # [batch_size, n_basis, 4]

    # G_new[i] = coeffs @ grams[i] @ coeffs^T
    temp = torch.bmm(coeffs_expanded, grams)  # [batch_size, n_basis, 4]
    gram_new = torch.bmm(temp, coeffs_expanded.transpose(1, 2))  # [batch_size, n_basis, n_basis]

    # Extract norms: ||B_i||^2 = G_new[i, i]
    norms_sq = torch.diagonal(gram_new, dim1=1, dim2=2)  # [batch_size, n_basis]
    norms_sq = torch.clamp(norms_sq, min=1e-12)  # Avoid division by zero
    norms = torch.sqrt(norms_sq)  # [batch_size, n_basis]

    # Extract pairwise cosines
    # cos(B1, B2) = G_new[0, 1] / (||B1|| * ||B2||)
    cos_12 = gram_new[:, 0, 1] / (norms[:, 0] * norms[:, 1])
    cos_13 = gram_new[:, 0, 2] / (norms[:, 0] * norms[:, 2])
    cos_23 = gram_new[:, 1, 2] / (norms[:, 1] * norms[:, 2])

    # Combine cosines and log(norms) into feature matrix
    # [batch_size, 6]: [cos(B1,B2), cos(B1,B3), cos(B2,B3), log(||B1||), log(||B2||), log(||B3||)]
    log_norms_0 = torch.log(norms[:, 0] + 1e-8)  # Add small epsilon to avoid log(0)
    log_norms_1 = torch.log(norms[:, 1] + 1e-8)
    log_norms_2 = torch.log(norms[:, 2] + 1e-8)

    features = torch.stack([cos_12, cos_13, cos_23, log_norms_0, log_norms_1, log_norms_2], dim=1)

    return features


def fisher_lda_loss(features: torch.Tensor, labels: torch.Tensor, reg: float = 1e-6) -> torch.Tensor:
    """
    Compute Fisher's LDA criterion as a loss (negative for maximization).

    Fisher's criterion: J = tr(S_B) / tr(S_W)
    where S_B is between-class scatter and S_W is within-class scatter.

    Args:
        features: [n_samples, n_features]
        labels: [n_samples] binary labels (0 or 1)
        reg: regularization term for numerical stability

    Returns:
        Negative Fisher criterion (to minimize)
    """
    # Separate classes
    mask_0 = (labels == 0)
    mask_1 = (labels == 1)

    features_0 = features[mask_0]
    features_1 = features[mask_1]

    if features_0.shape[0] == 0 or features_1.shape[0] == 0:
        return torch.tensor(0.0, device=features.device)

    # Class means
    mean_0 = torch.mean(features_0, dim=0)  # [n_features]
    mean_1 = torch.mean(features_1, dim=0)  # [n_features]
    overall_mean = torch.mean(features, dim=0)  # [n_features]

    # Between-class scatter: S_B = sum_k n_k (m_k - m)^T (m_k - m)
    n_0 = features_0.shape[0]
    n_1 = features_1.shape[0]

    diff_0 = mean_0 - overall_mean
    diff_1 = mean_1 - overall_mean

    s_b = n_0 * torch.sum(diff_0 ** 2) + n_1 * torch.sum(diff_1 ** 2)

    # Within-class scatter: S_W = sum_k sum_{x in class k} (x - m_k)^T (x - m_k)
    centered_0 = features_0 - mean_0.unsqueeze(0)
    centered_1 = features_1 - mean_1.unsqueeze(0)

    s_w = torch.sum(centered_0 ** 2) + torch.sum(centered_1 ** 2)

    # Fisher criterion: maximize S_B / S_W
    # Add regularization to avoid division by zero
    fisher_criterion = s_b / (s_w + reg)

    # Return negative (we want to maximize, but optimizer minimizes)
    return -fisher_criterion


def optimize_basis_for_layer(grams: torch.Tensor, labels: torch.Tensor,
                              n_epochs: int = 500,
                              lr: float = 0.01,
                              verbose: bool = False) -> Tuple[np.ndarray, float, List[float]]:
    """
    Optimize basis coefficients for a single layer using gradient descent.

    Args:
        grams: [n_samples, 4, 4] Gram matrices
        labels: [n_samples] binary labels
        n_epochs: number of optimization epochs
        lr: learning rate
        verbose: print progress

    Returns:
        coeffs: optimized coefficients [3, 4]
        final_loss: final Fisher criterion value
        loss_history: list of loss values during optimization
    """
    # Initialize model
    model = BasisCoefficients(n_basis=3)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        # Get current coefficients
        coeffs = model()

        # Compute features (now includes norms: 6 features instead of 3)
        features = compute_pairwise_cosines_and_norms_batch(grams, coeffs)

        # Compute Fisher LDA loss
        loss = fisher_lda_loss(features, labels)

        # Backward and optimize
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

        if verbose and (epoch % 100 == 0 or epoch == n_epochs - 1):
            print(f"    Epoch {epoch:4d}/{n_epochs}: Fisher = {-loss.item():.6f}")

    # Get final coefficients
    with torch.no_grad():
        final_coeffs = model().cpu().numpy()
        final_loss = loss_history[-1]

    return final_coeffs, final_loss, loss_history


def evaluate_basis(grams: torch.Tensor, labels: torch.Tensor, coeffs: np.ndarray) -> float:
    """
    Evaluate classification accuracy using sklearn LDA on the features.

    Args:
        grams: [n_samples, 4, 4]
        labels: [n_samples]
        coeffs: [3, 4]

    Returns:
        Classification accuracy
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler

    coeffs_tensor = torch.tensor(coeffs, dtype=torch.float32)

    with torch.no_grad():
        features = compute_pairwise_cosines_and_norms_batch(grams, coeffs_tensor)

    X = features.cpu().numpy()
    y = labels.cpu().numpy()

    if len(X) < 10 or len(np.unique(y)) < 2:
        return 0.0

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(X_scaled, y)
    y_pred = lda.predict(X_scaled)

    accuracy = np.mean(y_pred == y)
    return accuracy


def optimize_all_layers(results: List[Dict], num_layers: int,
                        n_epochs: int = 500,
                        lr: float = 0.01,
                        verbose: bool = False) -> Dict[int, Dict]:
    """
    Optimize basis coefficients for all layers.

    Returns:
        Dictionary mapping layer_idx -> {
            'coefficients': np.ndarray [3, 4],
            'fisher_criterion': float,
            'accuracy': float,
            'loss_history': List[float]
        }
    """
    layer_results = {}

    for layer_idx in range(num_layers):
        print(f"\n🔍 Optimizing layer {layer_idx}/{num_layers-1}")

        # Load data for this layer
        grams, labels = load_layer_data(results, layer_idx)

        if len(grams) < 10:
            print(f"    ⚠️  Insufficient samples ({len(grams)}) for layer {layer_idx}")
            continue

        if len(torch.unique(labels)) < 2:
            print(f"    ⚠️  Only one class present in layer {layer_idx}")
            continue

        print(f"    📊 Samples: {len(grams)} (correct: {torch.sum(labels).item()}, "
              f"incorrect: {len(labels) - torch.sum(labels).item()})")

        # Optimize
        coeffs, final_loss, loss_history = optimize_basis_for_layer(
            grams, labels, n_epochs=n_epochs, lr=lr, verbose=verbose
        )

        # Evaluate
        accuracy = evaluate_basis(grams, labels, coeffs)

        fisher_criterion = -final_loss  # Convert back from loss to criterion

        print(f"    ✅ Fisher criterion: {fisher_criterion:.6f}")
        print(f"    ✅ LDA accuracy: {accuracy:.4f}")

        layer_results[layer_idx] = {
            'coefficients': coeffs,
            'fisher_criterion': fisher_criterion,
            'accuracy': accuracy,
            'loss_history': loss_history,
            'n_samples': len(grams),
            'n_correct': int(torch.sum(labels).item()),
            'n_incorrect': int(len(labels) - torch.sum(labels).item()),
        }

    return layer_results


def save_layer_results(layer_results: Dict[int, Dict], output_path: Path):
    """Save layer-wise optimization results."""
    output_data = {}

    for layer_idx, data in layer_results.items():
        output_data[f'layer_{layer_idx}'] = {
            'coefficients': data['coefficients'].tolist(),
            'fisher_criterion': float(data['fisher_criterion']),
            'accuracy': float(data['accuracy']),
            'n_samples': data['n_samples'],
            'n_correct': data['n_correct'],
            'n_incorrect': data['n_incorrect'],
        }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n💾 Saved optimization results to {output_path}")


def print_summary(layer_results: Dict[int, Dict]):
    """Print summary statistics."""
    print("\n" + "="*80)
    print("📊 GRADIENT-BASED BASIS OPTIMIZATION SUMMARY")
    print("="*80)

    print(f"\n✅ Successfully optimized {len(layer_results)} layers")

    if layer_results:
        avg_accuracy = np.mean([r['accuracy'] for r in layer_results.values()])
        avg_fisher = np.mean([r['fisher_criterion'] for r in layer_results.values()])

        print(f"📈 Average LDA accuracy: {avg_accuracy:.4f}")
        print(f"📈 Average Fisher criterion: {avg_fisher:.6f}")

        print("\n📋 Per-layer statistics:")
        print(f"{'Layer':<8} {'Fisher':<14} {'Accuracy':<12} {'Samples':<10} {'Correct':<10} {'Incorrect':<10}")
        print("-" * 80)
        for layer_idx in sorted(layer_results.keys()):
            r = layer_results[layer_idx]
            print(f"{layer_idx:<8} {r['fisher_criterion']:<14.6f} {r['accuracy']:<12.4f} "
                  f"{r['n_samples']:<10} {r['n_correct']:<10} {r['n_incorrect']:<10}")

        # Show example coefficients
        example_layer = min(layer_results.keys())
        coeffs = layer_results[example_layer]['coefficients']
        print(f"\n🔧 Optimized basis coefficients (layer {example_layer}):")
        print(f"  B1 = {coeffs[0, 0]:+.4f}*V1 {coeffs[0, 1]:+.4f}*V2 {coeffs[0, 2]:+.4f}*V3 {coeffs[0, 3]:+.4f}*V4")
        print(f"  B2 = {coeffs[1, 0]:+.4f}*V1 {coeffs[1, 1]:+.4f}*V2 {coeffs[1, 2]:+.4f}*V3 {coeffs[1, 3]:+.4f}*V4")
        print(f"  B3 = {coeffs[2, 0]:+.4f}*V1 {coeffs[2, 1]:+.4f}*V2 {coeffs[2, 2]:+.4f}*V3 {coeffs[2, 3]:+.4f}*V4")
        print(f"  (Constraint check - each row should sum to 0):")
        print(f"    Sum B1 coeffs: {np.sum(coeffs[0]):.8f}")
        print(f"    Sum B2 coeffs: {np.sum(coeffs[1]):.8f}")
        print(f"    Sum B3 coeffs: {np.sum(coeffs[2]):.8f}")


def main(args):
    # Load results
    results = load_results(args.input_json)

    if not results:
        print("❌ No results found in input file")
        return

    # Get number of layers
    first_sample = results[0]
    gram_matrices = first_sample.get('gram_matrices', {})
    layer_keys = [k for k in gram_matrices.keys() if k.startswith('layer_')]
    num_layers = len(layer_keys)

    print(f"📏 Detected {num_layers} layers")

    # Optimize all layers
    print("\n" + "="*80)
    print("🎯 GRADIENT-BASED BASIS OPTIMIZATION")
    print("="*80)
    print(f"⚙️  Settings: epochs={args.n_epochs}, lr={args.lr}")

    layer_results = optimize_all_layers(
        results, num_layers,
        n_epochs=args.n_epochs,
        lr=args.lr,
        verbose=args.verbose
    )

    if not layer_results:
        print("\n❌ No layers successfully optimized")
        return

    # Save results
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_layer_results(layer_results, output_path)

    # Print summary
    print_summary(layer_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gradient-based LDA basis optimization from Gram matrices"
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default="results/basis_selection_results.json",
        help="Path to basis_selection.py output JSON file"
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="results/lda_basis_optimized.json",
        help="Path to save optimized basis results"
    )
    parser.add_argument(
        "--n_epochs",
        type=int,
        default=500,
        help="Number of optimization epochs per layer"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Learning rate for Adam optimizer"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed optimization progress"
    )

    args = parser.parse_args()
    main(args)
