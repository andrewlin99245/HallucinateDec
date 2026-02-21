#!/usr/bin/env python3
"""
XGBoost classifier for hallucination detection.

Uses optimized basis coefficients to extract features (3 cosines + 3 norms per layer)
and trains XGBoost to predict whether the model gives correct or incorrect responses.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
import xgboost as xgb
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


def compute_features_for_layer(gram: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """
    Compute 6 features for a single layer: 3 pairwise cosines + 3 log(norms).

    Returns:
        Features [6]: [cos(B1,B2), cos(B1,B3), cos(B2,B3), log(||B1||), log(||B2||), log(||B3||)]
    """
    # Compute new Gram matrix: G_new = coeffs @ G @ coeffs^T
    gram_new = coeffs @ gram @ coeffs.T  # [3, 3]

    # Extract norms
    norms_sq = np.diag(gram_new)  # [3]
    norms_sq = np.maximum(norms_sq, 1e-12)
    norms = np.sqrt(norms_sq)

    # Compute pairwise cosines
    cos_12 = gram_new[0, 1] / (norms[0] * norms[1])
    cos_13 = gram_new[0, 2] / (norms[0] * norms[2])
    cos_23 = gram_new[1, 2] / (norms[1] * norms[2])

    # Compute log(norms) - add small epsilon to avoid log(0)
    log_norm_0 = np.log(norms[0] + 1e-8)
    log_norm_1 = np.log(norms[1] + 1e-8)
    log_norm_2 = np.log(norms[2] + 1e-8)

    # Combine: [cos(B1,B2), cos(B1,B3), cos(B2,B3), log(||B1||), log(||B2||), log(||B3||)]
    return np.array([cos_12, cos_13, cos_23, log_norm_0, log_norm_1, log_norm_2])


def build_feature_matrix(results: List[Dict],
                         layer_coefficients: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Build feature matrix using 6 features per layer from all layers.

    Returns:
        X: feature matrix [n_samples, n_layers * 6]
        y: labels [n_samples] (1 for correct, 0 for incorrect)
        valid_indices: indices of successfully processed samples
    """
    sorted_layers = sorted(layer_coefficients.keys())
    n_layers = len(sorted_layers)

    X_list = []
    y_list = []
    valid_indices = []

    for idx, sample in enumerate(results):
        features_for_sample = []
        skip_sample = False

        # Extract 6 features from each layer
        for layer_idx in sorted_layers:
            try:
                gram = extract_gram_matrix_for_layer(sample, layer_idx)
                coeffs = layer_coefficients[layer_idx]
                layer_features = compute_features_for_layer(gram, coeffs)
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
        valid_indices.append(idx)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)

    print(f"📊 Built feature matrix: {X.shape} ({n_layers} layers × 6 features/layer)")
    print(f"   Samples: {len(y)} (correct: {np.sum(y)}, incorrect: {len(y) - np.sum(y)})")

    return X, y, valid_indices


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray,
                  X_test: np.ndarray, y_test: np.ndarray,
                  params: dict = None) -> Tuple[xgb.XGBClassifier, Dict]:
    """
    Train XGBoost classifier.

    Args:
        X_train, y_train: training data
        X_test, y_test: test data
        params: XGBoost parameters (optional)

    Returns:
        model: trained XGBoost model
        results: evaluation metrics
    """
    if params is None:
        params = {
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'use_label_encoder': False,
        }

    print("\n🔧 Training XGBoost classifier...")
    print(f"   Parameters: {params}")

    # Train model
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )

    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Prediction probabilities
    y_train_proba = model.predict_proba(X_train)[:, 1]
    y_test_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    train_auc = roc_auc_score(y_train, y_train_proba)
    test_auc = roc_auc_score(y_test, y_test_proba)

    print(f"\n📈 Training Results:")
    print(f"   Train Accuracy: {train_accuracy:.4f}")
    print(f"   Test Accuracy:  {test_accuracy:.4f}")
    print(f"   Train AUC-ROC:  {train_auc:.4f}")
    print(f"   Test AUC-ROC:   {test_auc:.4f}")

    # Detailed test set evaluation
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

    results = {
        'train_accuracy': float(train_accuracy),
        'test_accuracy': float(test_accuracy),
        'train_auc': float(train_auc),
        'test_auc': float(test_auc),
        'confusion_matrix': cm.tolist(),
    }

    return model, results


def analyze_feature_importance(model: xgb.XGBClassifier,
                               n_layers: int,
                               top_k: int = 20):
    """
    Analyze and display feature importance from XGBoost model.

    Args:
        model: trained XGBoost model
        n_layers: number of layers
        top_k: number of top features to display
    """
    print("\n" + "="*80)
    print("🔍 FEATURE IMPORTANCE ANALYSIS")
    print("="*80)

    # Get feature importance
    importance = model.feature_importances_

    # Create feature names
    feature_names = []
    feature_labels = ['cos(B1,B2)', 'cos(B1,B3)', 'cos(B2,B3)', '||B1||', '||B2||', '||B3||']
    for layer_idx in range(n_layers):
        for feat_name in feature_labels:
            feature_names.append(f"L{layer_idx}_{feat_name}")

    # Sort by importance
    sorted_indices = np.argsort(importance)[::-1]

    print(f"\n📊 Top {top_k} most important features:")
    print(f"{'Rank':<6} {'Feature':<25} {'Importance':<12} {'Bar':<30}")
    print("-" * 80)

    max_importance = importance[sorted_indices[0]]

    for rank, idx in enumerate(sorted_indices[:top_k], 1):
        feat_name = feature_names[idx]
        imp = importance[idx]
        bar_length = int(30 * imp / max_importance)
        bar = '█' * bar_length

        print(f"{rank:<6} {feat_name:<25} {imp:<12.6f} {bar}")

    # Aggregate importance by layer
    print(f"\n📈 Layer-wise importance (sum across all 6 features):")
    print(f"{'Layer':<8} {'Total Importance':<20} {'Bar':<30}")
    print("-" * 60)

    layer_importance = []
    for layer_idx in range(n_layers):
        start_idx = layer_idx * 6
        end_idx = start_idx + 6
        layer_imp = np.sum(importance[start_idx:end_idx])
        layer_importance.append((layer_idx, layer_imp))

    # Sort by importance
    layer_importance.sort(key=lambda x: x[1], reverse=True)
    max_layer_imp = layer_importance[0][1]

    for layer_idx, imp in layer_importance:
        bar_length = int(30 * imp / max_layer_imp)
        bar = '█' * bar_length
        print(f"{layer_idx:<8} {imp:<20.6f} {bar}")

    # Aggregate importance by feature type
    print(f"\n🎯 Feature type importance:")
    print(f"{'Feature Type':<20} {'Total Importance':<20}")
    print("-" * 40)

    feature_type_importance = {
        'cos(B1,B2)': 0.0,
        'cos(B1,B3)': 0.0,
        'cos(B2,B3)': 0.0,
        '||B1||': 0.0,
        '||B2||': 0.0,
        '||B3||': 0.0,
    }

    for layer_idx in range(n_layers):
        for feat_idx, feat_type in enumerate(feature_labels):
            global_idx = layer_idx * 6 + feat_idx
            feature_type_importance[feat_type] += importance[global_idx]

    for feat_type, imp in sorted(feature_type_importance.items(), key=lambda x: x[1], reverse=True):
        print(f"{feat_type:<20} {imp:<20.6f}")


def evaluate_flipping_strategy(model: xgb.XGBClassifier,
                               results: List[Dict],
                               layer_coefficients: Dict[int, np.ndarray],
                               valid_indices: List[int],
                               X: np.ndarray,
                               threshold: float = 0.5):
    """
    Evaluate the flipping strategy using XGBoost predictions.

    Args:
        model: trained XGBoost model
        results: original results
        layer_coefficients: basis coefficients
        valid_indices: indices of valid samples
        X: feature matrix
        threshold: probability threshold for flipping (default 0.5)
    """
    print("\n" + "="*80)
    print("🔄 EVALUATING FLIPPING STRATEGY WITH XGBOOST")
    print("="*80)

    # Get predictions and probabilities
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]  # Probability of being correct

    valid_samples = [results[i] for i in valid_indices]

    original_correct = 0
    flipped_correct = 0
    flip_count = 0
    flip_helped = 0
    flip_hurt = 0

    for i, sample in enumerate(valid_samples):
        model_response = sample['response'].strip()
        ground_truth = sample['label'].strip()

        # Original accuracy
        original_is_correct = (model_response.lower() == ground_truth.lower())
        if original_is_correct:
            original_correct += 1

        # Flipping strategy: flip if XGBoost predicts incorrect (y_pred == 0)
        # Or use probability: flip if P(correct) < threshold
        should_flip = (y_proba[i] < threshold)

        if should_flip:
            flipped_response = flip_answer(model_response)
            flip_count += 1
        else:
            flipped_response = model_response

        # Check if flipped answer is correct
        flipped_is_correct = (flipped_response.lower() == ground_truth.lower())
        if flipped_is_correct:
            flipped_correct += 1

        # Track flip effectiveness
        if should_flip:
            if flipped_is_correct and not original_is_correct:
                flip_helped += 1
            elif not flipped_is_correct and original_is_correct:
                flip_hurt += 1

    original_accuracy = original_correct / len(valid_samples)
    flipped_accuracy = flipped_correct / len(valid_samples)
    improvement = flipped_accuracy - original_accuracy

    print(f"\n🎯 Flipping Strategy Results (threshold={threshold}):")
    print(f"   Original model accuracy:  {original_accuracy:.4f} ({original_correct}/{len(valid_samples)})")
    print(f"   Flipped accuracy:         {flipped_accuracy:.4f} ({flipped_correct}/{len(valid_samples)})")
    print(f"   Improvement:              {improvement:+.4f} ({improvement*100:+.2f}%)")
    print(f"   Number of flips:          {flip_count} ({flip_count/len(valid_samples)*100:.1f}%)")

    if flip_count > 0:
        print(f"\n📈 Flip Effectiveness:")
        print(f"   Flips that helped:   {flip_helped} ({flip_helped/flip_count*100:.1f}%)")
        print(f"   Flips that hurt:     {flip_hurt} ({flip_hurt/flip_count*100:.1f}%)")
        print(f"   Flip success rate:   {flip_helped/(flip_helped+flip_hurt)*100:.1f}%")

    return {
        'original_accuracy': float(original_accuracy),
        'flipped_accuracy': float(flipped_accuracy),
        'improvement': float(improvement),
        'flip_count': int(flip_count),
        'flip_helped': int(flip_helped),
        'flip_hurt': int(flip_hurt),
    }


def flip_answer(answer: str) -> str:
    """Flip Yes <-> No"""
    answer_lower = answer.strip().lower()
    if 'yes' in answer_lower:
        return 'No'
    else:
        return 'Yes'


def evaluate_flipping_on_test_set(model: xgb.XGBClassifier,
                                 results: List[Dict],
                                 layer_coefficients: Dict[int, np.ndarray],
                                 X_test: np.ndarray,
                                 y_test: np.ndarray,
                                 test_indices: List[int],
                                 threshold: float = 0.5):
    """
    Evaluate flipping strategy on TEST SET ONLY for honest performance estimate.
    """
    # Get predictions
    y_proba = model.predict_proba(X_test)[:, 1]

    test_samples = [results[i] for i in test_indices]

    original_correct = 0
    flipped_correct = 0
    flip_count = 0
    flip_helped = 0
    flip_hurt = 0

    for i, sample in enumerate(test_samples):
        model_response = sample['response'].strip()
        ground_truth = sample['label'].strip()

        # Original accuracy
        original_is_correct = (model_response.lower() == ground_truth.lower())
        if original_is_correct:
            original_correct += 1

        # Flipping strategy
        should_flip = (y_proba[i] < threshold)

        if should_flip:
            flipped_response = flip_answer(model_response)
            flip_count += 1
        else:
            flipped_response = model_response

        # Check flipped answer
        flipped_is_correct = (flipped_response.lower() == ground_truth.lower())
        if flipped_is_correct:
            flipped_correct += 1

        # Track effectiveness
        if should_flip:
            if flipped_is_correct and not original_is_correct:
                flip_helped += 1
            elif not flipped_is_correct and original_is_correct:
                flip_hurt += 1

    original_accuracy = original_correct / len(test_samples)
    flipped_accuracy = flipped_correct / len(test_samples)
    improvement = flipped_accuracy - original_accuracy

    print(f"\n🎯 Test Set Flipping Results (threshold={threshold}):")
    print(f"   Original model accuracy:  {original_accuracy:.4f} ({original_correct}/{len(test_samples)})")
    print(f"   Flipped accuracy:         {flipped_accuracy:.4f} ({flipped_correct}/{len(test_samples)})")
    print(f"   Improvement:              {improvement:+.4f} ({improvement*100:+.2f}%)")
    print(f"   Number of flips:          {flip_count} ({flip_count/len(test_samples)*100:.1f}%)")

    if flip_count > 0:
        print(f"\n📈 Flip Effectiveness:")
        print(f"   Flips that helped:   {flip_helped} ({flip_helped/flip_count*100:.1f}%)")
        print(f"   Flips that hurt:     {flip_hurt} ({flip_hurt/flip_count*100:.1f}%)")
        flip_success = flip_helped/(flip_helped+flip_hurt)*100 if (flip_helped+flip_hurt) > 0 else 0
        print(f"   Flip success rate:   {flip_success:.1f}%")

    return {
        'original_accuracy': float(original_accuracy),
        'flipped_accuracy': float(flipped_accuracy),
        'improvement': float(improvement),
        'flip_count': int(flip_count),
        'flip_helped': int(flip_helped),
        'flip_hurt': int(flip_hurt),
    }


def save_results(results: Dict, model_path: str, output_path: Path):
    """Save evaluation results and model."""
    # Save results JSON
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Saved evaluation results to {output_path}")

    # Note: XGBoost model is saved separately using model.save_model()


def main(args):
    # Load data
    results = load_results(args.input_json)
    layer_coefficients = load_optimized_coefficients(args.coefficients_json)

    if not results or not layer_coefficients:
        print("❌ Failed to load data")
        return

    # Build features
    print("\n" + "="*80)
    print("📊 BUILDING FEATURE MATRIX")
    print("="*80)
    X, y, valid_indices = build_feature_matrix(results, layer_coefficients)

    if len(X) < 20:
        print("❌ Insufficient samples for training")
        return

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    print(f"\n📊 Data split:")
    print(f"   Training: {len(y_train)} samples (correct: {np.sum(y_train)}, incorrect: {len(y_train) - np.sum(y_train)})")
    print(f"   Testing:  {len(y_test)} samples (correct: {np.sum(y_test)}, incorrect: {len(y_test) - np.sum(y_test)})")

    # Train initial model for feature selection
    print("\n" + "="*80)
    print("🔍 FEATURE SELECTION")
    print("="*80)

    xgb_params = {
        'max_depth': args.max_depth,
        'learning_rate': args.learning_rate,
        'n_estimators': args.n_estimators,
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'use_label_encoder': False,
    }

    print(f"Training initial model on all {X_train.shape[1]} features...")
    initial_model = xgb.XGBClassifier(**xgb_params)
    initial_model.fit(X_train, y_train, verbose=False)

    # Get feature importance and select top K
    feature_importance = initial_model.feature_importances_
    top_indices = np.argsort(feature_importance)[::-1][:args.top_features]

    print(f"✅ Selected top {args.top_features} features based on importance")

    # Create feature names for reference
    n_layers = len(layer_coefficients)
    feature_labels = ['cos(B1,B2)', 'cos(B1,B3)', 'cos(B2,B3)', 'log||B1||', 'log||B2||', 'log||B3||']
    feature_names = []
    for layer_idx in range(n_layers):
        for feat_name in feature_labels:
            feature_names.append(f"L{layer_idx}_{feat_name}")

    print(f"\n📋 Selected features:")
    for rank, idx in enumerate(top_indices[:10], 1):
        print(f"  {rank}. {feature_names[idx]}: {feature_importance[idx]:.6f}")
    if args.top_features > 10:
        print(f"  ... and {args.top_features - 10} more")

    # Filter features
    X_train_selected = X_train[:, top_indices]
    X_test_selected = X_test[:, top_indices]
    X_selected = X[:, top_indices]

    print(f"\n📊 Reduced features: {X.shape[1]} → {X_selected.shape[1]}")

    # Train XGBoost with selected features
    print("\n" + "="*80)
    print("🚀 TRAINING XGBOOST WITH SELECTED FEATURES")
    print("="*80)

    model, train_results = train_xgboost(X_train_selected, y_train, X_test_selected, y_test, xgb_params)

    # Cross-validation for more reliable performance estimate
    print("\n" + "="*80)
    print("🔄 CROSS-VALIDATION")
    print("="*80)

    cv_model = xgb.XGBClassifier(**xgb_params)
    cv_scores = cross_val_score(cv_model, X_selected, y, cv=args.cv_folds, scoring='accuracy')

    print(f"\n📊 {args.cv_folds}-Fold Cross-Validation Results:")
    print(f"   Fold accuracies: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"   Mean CV Accuracy: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
    print(f"   Min: {np.min(cv_scores):.4f}, Max: {np.max(cv_scores):.4f}")

    # Feature importance analysis (only show top features used)
    print("\n" + "="*80)
    print(f"🔍 FEATURE IMPORTANCE (Top {args.top_features} Features)")
    print("="*80)

    print(f"\n📊 Importance of selected features:")
    selected_importance = model.feature_importances_
    for rank, local_idx in enumerate(np.argsort(selected_importance)[::-1][:min(20, args.top_features)], 1):
        global_idx = top_indices[local_idx]
        feat_name = feature_names[global_idx]
        imp = selected_importance[local_idx]
        print(f"  {rank}. {feat_name}: {imp:.6f}")

    # Evaluate flipping strategy on TEST SET ONLY (honest evaluation)
    print("\n" + "="*80)
    print("🔄 EVALUATING FLIPPING STRATEGY ON TEST SET")
    print("="*80)

    # Get test set indices
    test_absolute_indices = [valid_indices[i] for i in range(len(valid_indices)) if i in range(len(X_train), len(X))]
    test_flip_results = evaluate_flipping_on_test_set(
        model, results, layer_coefficients, X_test_selected, y_test, test_absolute_indices,
        threshold=args.flip_threshold
    )

    # Combine results
    all_results = {
        'xgboost_params': xgb_params,
        'feature_selection': {
            'n_features_original': X.shape[1],
            'n_features_selected': args.top_features,
            'selected_feature_names': [feature_names[i] for i in top_indices],
        },
        'train_test_split': {
            'test_size': args.test_size,
            'n_train': len(y_train),
            'n_test': len(y_test),
        },
        'cross_validation': {
            'n_folds': args.cv_folds,
            'cv_scores': cv_scores.tolist(),
            'cv_mean': float(np.mean(cv_scores)),
            'cv_std': float(np.std(cv_scores)),
        },
        'classification_results': train_results,
        'test_set_flipping_results': test_flip_results,
    }

    # Save results
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(all_results, args.model_path, output_path)

    # Save model
    model.save_model(args.model_path)
    print(f"💾 Saved XGBoost model to {args.model_path}")

    print("\n" + "="*80)
    print("✅ XGBOOST TRAINING AND EVALUATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="XGBoost classifier for hallucination detection"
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
        "--output_json",
        type=str,
        default="results/xgboost_results.json",
        help="Path to save evaluation results"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="results/xgboost_model.json",
        help="Path to save trained XGBoost model"
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data for testing (default: 0.2)"
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=6,
        help="Maximum tree depth (default: 6)"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.1,
        help="Learning rate (default: 0.1)"
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=200,
        help="Number of boosting rounds (default: 200)"
    )
    parser.add_argument(
        "--flip_threshold",
        type=float,
        default=0.5,
        help="Probability threshold for flipping (default: 0.5)"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Number of top features to display (default: 20)"
    )
    parser.add_argument(
        "--top_features",
        type=int,
        default=30,
        help="Number of top features to select for training (default: 30)"
    )
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5)"
    )

    args = parser.parse_args()
    main(args)
