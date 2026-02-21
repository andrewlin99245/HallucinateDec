#!/usr/bin/env python3
"""
Flip model predictions based on LDA classifier predictions.

If the LDA classifier predicts the model will give an incorrect response,
flip the model's answer (Yes -> No, No -> Yes) and compute the new accuracy.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')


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
            coeffs = np.array(value['coefficients'], dtype=np.float32)
            coefficients[layer_idx] = coeffs

    print(f"📂 Loaded optimized coefficients for {len(coefficients)} layers from {json_path}")
    return coefficients


def extract_gram_matrix_for_layer(sample: Dict, layer_idx: int) -> np.ndarray:
    """Extract the Gram matrix for a specific layer from a sample."""
    gram_matrices = sample.get('gram_matrices', {})
    layer_key = f'layer_{layer_idx}'
    gram_data = gram_matrices.get(layer_key)

    if gram_data is None:
        raise ValueError(f"Layer {layer_idx} not found in sample {sample.get('entry_id')}")

    return np.array(gram_data, dtype=np.float64)


def compute_pairwise_cosines_and_norms(gram: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarities and log(norms) for a single Gram matrix.

    Returns:
        Features [6]: [cos(B1,B2), cos(B1,B3), cos(B2,B3), log(||B1||), log(||B2||), log(||B3||)]
    """
    gram_new = coeffs @ gram @ coeffs.T
    norms_sq = np.diag(gram_new)
    norms_sq = np.maximum(norms_sq, 1e-12)
    norms = np.sqrt(norms_sq)

    cos_12 = gram_new[0, 1] / (norms[0] * norms[1])
    cos_13 = gram_new[0, 2] / (norms[0] * norms[2])
    cos_23 = gram_new[1, 2] / (norms[1] * norms[2])

    # Compute log(norms)
    log_norm_0 = np.log(norms[0] + 1e-8)
    log_norm_1 = np.log(norms[1] + 1e-8)
    log_norm_2 = np.log(norms[2] + 1e-8)

    # Combine cosines and log(norms)
    return np.array([cos_12, cos_13, cos_23, log_norm_0, log_norm_1, log_norm_2])


def build_multilayer_features(results: List[Dict],
                               layer_coefficients: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Build feature matrix using features from all layers.

    Returns:
        X: feature matrix [n_samples, n_features]
        y: labels [n_samples] (1 for correct, 0 for incorrect)
        valid_indices: indices of samples that were successfully processed
    """
    sorted_layers = sorted(layer_coefficients.keys())

    X_list = []
    y_list = []
    valid_indices = []

    for idx, sample in enumerate(results):
        features_for_sample = []
        skip_sample = False

        for layer_idx in sorted_layers:
            try:
                gram = extract_gram_matrix_for_layer(sample, layer_idx)
                coeffs = layer_coefficients[layer_idx]
                layer_features = compute_pairwise_cosines_and_norms(gram, coeffs)
                features_for_sample.extend(layer_features)
            except (ValueError, KeyError):
                skip_sample = True
                break

        if skip_sample:
            continue

        is_correct = (sample['response'].strip().lower() == sample['label'].strip().lower())
        label = 1 if is_correct else 0

        X_list.append(features_for_sample)
        y_list.append(label)
        valid_indices.append(idx)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)

    print(f"📊 Built feature matrix: {X.shape}")
    print(f"   Samples: {len(y)} (correct: {np.sum(y)}, incorrect: {len(y) - np.sum(y)})")

    return X, y, valid_indices


def flip_answer(answer: str) -> str:
    """Flip Yes <-> No"""
    answer_lower = answer.strip().lower()
    if 'yes' in answer_lower:
        return 'No'
    else:
        return 'Yes'


def evaluate_with_flipping(results: List[Dict],
                           layer_coefficients: Dict[int, np.ndarray],
                           test_size: float = 0.2) -> Dict:
    """
    Train LDA classifier and evaluate flipped predictions.

    Strategy:
    - Train LDA on training set
    - For test set: if LDA predicts "incorrect", flip the model's answer
    - Compute accuracy after flipping
    """
    print("\n" + "="*80)
    print("🔄 EVALUATING PREDICTION FLIPPING STRATEGY")
    print("="*80)

    # Build features
    X, y, valid_indices = build_multilayer_features(results, layer_coefficients)

    if len(X) < 20:
        print("❌ Insufficient samples")
        return {}

    # Create a list of valid samples
    valid_samples = [results[i] for i in valid_indices]

    # Split data
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)), test_size=test_size, random_state=42, stratify=y
    )

    print(f"\n📊 Data split:")
    print(f"   Training: {len(y_train)} samples")
    print(f"   Testing:  {len(y_test)} samples")

    # Train LDA on training set
    print("\n🔧 Training LDA classifier on training set...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(X_train_scaled, y_train)

    # Get LDA predictions on test set
    # lda_pred = 1 means "model will be correct", 0 means "model will be incorrect"
    lda_pred_test = lda.predict(X_test_scaled)

    print(f"\n📈 LDA predictions on test set:")
    print(f"   Predicted correct: {np.sum(lda_pred_test)}")
    print(f"   Predicted incorrect: {len(lda_pred_test) - np.sum(lda_pred_test)}")

    # Evaluate flipping strategy on test set
    test_samples = [valid_samples[i] for i in idx_test]

    original_correct = 0
    flipped_correct = 0
    flip_count = 0

    flip_details = []

    for i, sample in enumerate(test_samples):
        model_response = sample['response'].strip()
        ground_truth = sample['label'].strip()
        lda_prediction = lda_pred_test[i]  # 1 = correct, 0 = incorrect

        # Original accuracy
        original_is_correct = (model_response.lower() == ground_truth.lower())
        if original_is_correct:
            original_correct += 1

        # Flipping strategy: flip if LDA predicts incorrect
        if lda_prediction == 0:  # LDA thinks model will be wrong
            flipped_response = flip_answer(model_response)
            flip_count += 1
        else:  # LDA thinks model will be correct
            flipped_response = model_response

        # Check if flipped answer is correct
        flipped_is_correct = (flipped_response.lower() == ground_truth.lower())
        if flipped_is_correct:
            flipped_correct += 1

        flip_details.append({
            'audio_index': sample.get('audio_index'),
            'entry_id': sample.get('entry_id'),
            'ground_truth': ground_truth,
            'model_response': model_response,
            'lda_prediction': 'correct' if lda_prediction == 1 else 'incorrect',
            'flipped_response': flipped_response,
            'original_correct': bool(original_is_correct),
            'flipped_correct': bool(flipped_is_correct),
            'was_flipped': bool(lda_prediction == 0),
        })

    original_accuracy = original_correct / len(test_samples)
    flipped_accuracy = flipped_correct / len(test_samples)
    improvement = flipped_accuracy - original_accuracy

    print("\n" + "="*80)
    print("📊 RESULTS")
    print("="*80)

    print(f"\n🎯 Test Set Performance:")
    print(f"   Original model accuracy:  {original_accuracy:.4f} ({original_correct}/{len(test_samples)})")
    print(f"   Flipped accuracy:         {flipped_accuracy:.4f} ({flipped_correct}/{len(test_samples)})")
    print(f"   Improvement:              {improvement:+.4f} ({improvement*100:+.2f}%)")
    print(f"   Number of flips:          {flip_count} ({flip_count/len(test_samples)*100:.1f}%)")

    # Analyze flip effectiveness
    flip_helped = 0
    flip_hurt = 0
    flip_neutral = 0

    for detail in flip_details:
        if detail['was_flipped']:
            if detail['flipped_correct'] and not detail['original_correct']:
                flip_helped += 1
            elif not detail['flipped_correct'] and detail['original_correct']:
                flip_hurt += 1
            else:
                flip_neutral += 1

    if flip_count > 0:
        print(f"\n📈 Flip Effectiveness:")
        print(f"   Flips that helped:   {flip_helped} ({flip_helped/flip_count*100:.1f}%)")
        print(f"   Flips that hurt:     {flip_hurt} ({flip_hurt/flip_count*100:.1f}%)")
        print(f"   Flips with no change: {flip_neutral} ({flip_neutral/flip_count*100:.1f}%)")

    # Also evaluate on full dataset (train + test)
    print("\n" + "="*80)
    print("📊 FULL DATASET EVALUATION (Train + Test)")
    print("="*80)

    # Get predictions on full dataset
    X_full_scaled = scaler.transform(X)
    lda_pred_full = lda.predict(X_full_scaled)

    full_original_correct = 0
    full_flipped_correct = 0
    full_flip_count = 0

    for i, sample in enumerate(valid_samples):
        model_response = sample['response'].strip()
        ground_truth = sample['label'].strip()
        lda_prediction = lda_pred_full[i]

        original_is_correct = (model_response.lower() == ground_truth.lower())
        if original_is_correct:
            full_original_correct += 1

        if lda_prediction == 0:
            flipped_response = flip_answer(model_response)
            full_flip_count += 1
        else:
            flipped_response = model_response

        flipped_is_correct = (flipped_response.lower() == ground_truth.lower())
        if flipped_is_correct:
            full_flipped_correct += 1

    full_original_accuracy = full_original_correct / len(valid_samples)
    full_flipped_accuracy = full_flipped_correct / len(valid_samples)
    full_improvement = full_flipped_accuracy - full_original_accuracy

    print(f"\n🎯 Full Dataset Performance:")
    print(f"   Original model accuracy:  {full_original_accuracy:.4f} ({full_original_correct}/{len(valid_samples)})")
    print(f"   Flipped accuracy:         {full_flipped_accuracy:.4f} ({full_flipped_correct}/{len(valid_samples)})")
    print(f"   Improvement:              {full_improvement:+.4f} ({full_improvement*100:+.2f}%)")
    print(f"   Number of flips:          {full_flip_count} ({full_flip_count/len(valid_samples)*100:.1f}%)")

    results_dict = {
        'test_set': {
            'original_accuracy': float(original_accuracy),
            'flipped_accuracy': float(flipped_accuracy),
            'improvement': float(improvement),
            'n_samples': len(test_samples),
            'n_original_correct': int(original_correct),
            'n_flipped_correct': int(flipped_correct),
            'n_flips': int(flip_count),
            'flip_percentage': float(flip_count / len(test_samples) * 100),
            'flip_helped': int(flip_helped),
            'flip_hurt': int(flip_hurt),
            'flip_neutral': int(flip_neutral),
        },
        'full_dataset': {
            'original_accuracy': float(full_original_accuracy),
            'flipped_accuracy': float(full_flipped_accuracy),
            'improvement': float(full_improvement),
            'n_samples': len(valid_samples),
            'n_original_correct': int(full_original_correct),
            'n_flipped_correct': int(full_flipped_correct),
            'n_flips': int(full_flip_count),
            'flip_percentage': float(full_flip_count / len(valid_samples) * 100),
        },
        'flip_details': flip_details,
    }

    return results_dict


def save_results(results: Dict, output_path: Path):
    """Save evaluation results to JSON."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Saved results to {output_path}")


def main(args):
    # Load data
    results = load_results(args.input_json)
    layer_coefficients = load_optimized_coefficients(args.coefficients_json)

    if not results or not layer_coefficients:
        print("❌ Failed to load data")
        return

    # Evaluate flipping strategy
    eval_results = evaluate_with_flipping(
        results, layer_coefficients, test_size=args.test_size
    )

    if not eval_results:
        return

    # Save results
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(eval_results, output_path)

    print("\n" + "="*80)
    print("✅ EVALUATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Flip model predictions based on LDA classifier"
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
        default="results/flipped_predictions.json",
        help="Path to save evaluation results"
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing (default: 0.2)"
    )

    args = parser.parse_args()
    main(args)
