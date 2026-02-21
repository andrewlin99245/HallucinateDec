#!/usr/bin/env python3
"""
Multi-layer LDA classifier using all layer features combined.

Uses the optimized basis coefficients from each layer to compute features,
then trains a single LDA classifier using features from all layers to predict
whether the model gives correct or incorrect responses.
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings

warnings.filterwarnings('ignore')


def load_results(json_path: str) -> List[Dict]:
    """Load basis selection results from JSON file."""
    with open(json_path, 'r') as f:
        results = json.load(f)
    print(f"📂 Loaded {len(results)} samples from {json_path}")
    return results


def load_optimized_coefficients(json_path: str) -> Dict[int, np.ndarray]:
    """
    Load optimized basis coefficients for all layers.

    Returns:
        Dictionary mapping layer_idx -> coefficients array [3, 4]
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    coefficients = {}
    for key, value in data.items():
        if key.startswith('layer_'):
            layer_idx = int(key.split('_')[1])
            coeffs = np.array(value['coefficients'], dtype=np.float32)
            coefficients[layer_idx] = coeffs

    print(f"📂 Loaded optimized coefficients for {len(coefficients)} layers from {json_path}")
    return coefficients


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


def compute_pairwise_cosines(gram: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarities for a single Gram matrix.

    Args:
        gram: Gram matrix [4, 4]
        coeffs: coefficient matrix [3, 4]

    Returns:
        Pairwise cosines [3]: [cos(B1, B2), cos(B1, B3), cos(B2, B3)]
    """
    # Compute new Gram matrix: G_new = coeffs @ G @ coeffs^T
    gram_new = coeffs @ gram @ coeffs.T  # [3, 3]

    # Extract norms
    norms_sq = np.diag(gram_new)  # [3]
    norms_sq = np.maximum(norms_sq, 1e-12)
    norms = np.sqrt(norms_sq)

    # Compute cosines
    cos_12 = gram_new[0, 1] / (norms[0] * norms[1])
    cos_13 = gram_new[0, 2] / (norms[0] * norms[2])
    cos_23 = gram_new[1, 2] / (norms[1] * norms[2])

    return np.array([cos_12, cos_13, cos_23])


def build_multilayer_features(results: List[Dict],
                               layer_coefficients: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Build feature matrix using features from all layers.

    Args:
        results: list of sample dictionaries
        layer_coefficients: mapping from layer_idx -> coefficients [3, 4]

    Returns:
        X: feature matrix of shape [n_samples, n_layers * 3]
           Each sample has 3 features per layer (pairwise cosines)
        y: labels [n_samples] (1 for correct, 0 for incorrect)
        sample_ids: list of sample identifiers for tracking
    """
    sorted_layers = sorted(layer_coefficients.keys())
    n_layers = len(sorted_layers)
    n_features_per_layer = 3
    total_features = n_layers * n_features_per_layer

    X_list = []
    y_list = []
    sample_ids = []

    for sample in results:
        features_for_sample = []
        skip_sample = False

        # Extract features from each layer
        for layer_idx in sorted_layers:
            try:
                gram = extract_gram_matrix_for_layer(sample, layer_idx)
                coeffs = layer_coefficients[layer_idx]
                layer_features = compute_pairwise_cosines(gram, coeffs)
                features_for_sample.extend(layer_features)
            except (ValueError, KeyError):
                skip_sample = True
                break

        if skip_sample:
            continue

        # Determine label
        is_correct = (sample['response'].strip().lower() == sample['label'].strip().lower())
        label = 1 if is_correct else 0

        X_list.append(features_for_sample)
        y_list.append(label)
        sample_ids.append(sample.get('entry_id', sample.get('audio_index', 'unknown')))

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)

    print(f"📊 Built feature matrix: {X.shape} ({n_layers} layers × {n_features_per_layer} features/layer)")
    print(f"   Samples: {len(y)} (correct: {np.sum(y)}, incorrect: {len(y) - np.sum(y)})")

    return X, y, sample_ids


def train_and_evaluate_lda(X: np.ndarray, y: np.ndarray,
                           test_size: float = 0.2,
                           use_cv: bool = True,
                           cv_folds: int = 5) -> Dict:
    """
    Train and evaluate LDA classifier.

    Args:
        X: feature matrix [n_samples, n_features]
        y: labels [n_samples]
        test_size: fraction of data to use for testing
        use_cv: whether to use cross-validation
        cv_folds: number of CV folds

    Returns:
        Dictionary with evaluation results
    """
    print("\n" + "="*80)
    print("🎯 TRAINING MULTI-LAYER LDA CLASSIFIER")
    print("="*80)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    print(f"\n📊 Data split:")
    print(f"   Training: {len(y_train)} samples (correct: {np.sum(y_train)}, incorrect: {len(y_train) - np.sum(y_train)})")
    print(f"   Testing:  {len(y_test)} samples (correct: {np.sum(y_test)}, incorrect: {len(y_test) - np.sum(y_test)})")

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train LDA
    print("\n🔧 Training LDA classifier...")
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(X_train_scaled, y_train)

    # Predictions
    y_train_pred = lda.predict(X_train_scaled)
    y_test_pred = lda.predict(X_test_scaled)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    print(f"\n📈 Accuracy:")
    print(f"   Training: {train_accuracy:.4f}")
    print(f"   Testing:  {test_accuracy:.4f}")

    # Cross-validation
    if use_cv:
        print(f"\n🔄 Cross-validation ({cv_folds}-fold)...")
        cv_scores = cross_val_score(lda, X_train_scaled, y_train, cv=cv_folds, scoring='accuracy')
        print(f"   CV Accuracy: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
        print(f"   Folds: {cv_scores}")

    # Detailed evaluation on test set
    print(f"\n📋 Test Set Classification Report:")
    print(classification_report(y_test, y_test_pred,
                                target_names=['Incorrect', 'Correct'],
                                digits=4))

    print(f"📊 Test Set Confusion Matrix:")
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"                Predicted")
    print(f"                Incorrect  Correct")
    print(f"   Actual Incorrect  {cm[0, 0]:6d}    {cm[0, 1]:6d}")
    print(f"          Correct    {cm[1, 0]:6d}    {cm[1, 1]:6d}")

    # Return results
    results = {
        'train_accuracy': float(train_accuracy),
        'test_accuracy': float(test_accuracy),
        'cv_scores': cv_scores.tolist() if use_cv else None,
        'cv_mean': float(np.mean(cv_scores)) if use_cv else None,
        'cv_std': float(np.std(cv_scores)) if use_cv else None,
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(
            y_test, y_test_pred,
            target_names=['Incorrect', 'Correct'],
            output_dict=True
        ),
        'n_features': X.shape[1],
        'n_train_samples': len(y_train),
        'n_test_samples': len(y_test),
    }

    return results, lda, scaler


def save_results(results: Dict, output_path: Path):
    """Save evaluation results to JSON."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Saved evaluation results to {output_path}")


def analyze_feature_importance(lda, scaler, n_layers: int, feature_names: List[str] = None):
    """
    Analyze which features (layers) are most important for classification.

    Args:
        lda: trained LDA model
        scaler: fitted StandardScaler
        n_layers: number of layers
        feature_names: optional list of feature names
    """
    print("\n" + "="*80)
    print("🔍 FEATURE IMPORTANCE ANALYSIS")
    print("="*80)

    # LDA coefficients (discriminant vector)
    coeffs = lda.coef_[0]  # [n_features]

    # Get feature indices sorted by absolute coefficient value
    sorted_indices = np.argsort(np.abs(coeffs))[::-1]

    print(f"\n📊 Top 20 most important features:")
    print(f"{'Rank':<6} {'Layer':<8} {'Feature':<15} {'Coefficient':<15}")
    print("-" * 60)

    feature_labels = ['cos(B1,B2)', 'cos(B1,B3)', 'cos(B2,B3)']

    for rank, idx in enumerate(sorted_indices[:20], 1):
        layer_idx = idx // 3
        feature_idx = idx % 3
        feature_name = feature_labels[feature_idx]
        coeff = coeffs[idx]

        print(f"{rank:<6} {layer_idx:<8} {feature_name:<15} {coeff:+.6f}")

    # Aggregate importance by layer
    print(f"\n📈 Layer-wise importance (sum of absolute coefficients):")
    print(f"{'Layer':<8} {'Total Importance':<20} {'Bar':<30}")
    print("-" * 60)

    layer_importance = []
    for layer_idx in range(n_layers):
        start_idx = layer_idx * 3
        end_idx = start_idx + 3
        layer_coeffs = coeffs[start_idx:end_idx]
        importance = np.sum(np.abs(layer_coeffs))
        layer_importance.append((layer_idx, importance))

    # Sort by importance
    layer_importance.sort(key=lambda x: x[1], reverse=True)

    max_importance = max(imp for _, imp in layer_importance)

    for layer_idx, importance in layer_importance:
        bar_length = int(30 * importance / max_importance)
        bar = '█' * bar_length
        print(f"{layer_idx:<8} {importance:<20.6f} {bar}")


def main(args):
    # Load data
    results = load_results(args.input_json)
    layer_coefficients = load_optimized_coefficients(args.coefficients_json)

    if not results or not layer_coefficients:
        print("❌ Failed to load data")
        return

    # Build features
    X, y, sample_ids = build_multilayer_features(results, layer_coefficients)

    if len(X) < 20:
        print("❌ Insufficient samples for training")
        return

    # Train and evaluate
    eval_results, lda, scaler = train_and_evaluate_lda(
        X, y,
        test_size=args.test_size,
        use_cv=args.use_cv,
        cv_folds=args.cv_folds
    )

    # Analyze feature importance
    n_layers = len(layer_coefficients)
    analyze_feature_importance(lda, scaler, n_layers)

    # Save results
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(eval_results, output_path)

    print("\n" + "="*80)
    print("✅ MULTI-LAYER LDA CLASSIFICATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-layer LDA classifier using all layer features"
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
        default="results/lda_basis_optimized.json",
        help="Path to optimized coefficients JSON file"
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="results/multilayer_lda_evaluation.json",
        help="Path to save evaluation results"
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing (default: 0.2)"
    )
    parser.add_argument(
        "--use_cv",
        action="store_true",
        default=True,
        help="Use cross-validation (default: True)"
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5)"
    )

    args = parser.parse_args()
    main(args)
