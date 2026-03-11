"""
src/model.py — Model training and evaluation for CMS HRRP data.

Trains 3 models:
  1. Decision Tree (max_depth=5) — for interpretability and tree diagram
  2. Random Forest (300 estimators) — ensemble baseline
  3. XGBoost (300 estimators) — gradient boosting primary model

Generates 8 visualizations:
  - Decision tree diagram
  - Feature importance comparison (all 3 models)
  - ROC curve (all 3 models)
  - Confusion matrix (best model)
  - SHAP summary plot (best model)
  - SHAP waterfall (highest risk hospital)
  - Risk score distribution histogram
  - Feature correlation heatmap
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay
)
import joblib
import warnings
warnings.filterwarnings('ignore')

# Try importing xgboost and shap
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    print("WARNING: xgboost not installed. Skipping XGBoost model.")
    HAS_XGBOOST = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    print("WARNING: shap not installed. Skipping SHAP visualizations.")
    HAS_SHAP = False


# Feature names for readable outputs
FEATURE_NAMES = [
    'number_of_discharges', 'predicted_readmission_rate',
    'state_enc', 'measure_name_enc', 'volume_bucket_enc'
]

SHORT_FEATURE_NAMES = [
    'Discharges', 'Predicted Rate',
    'State', 'Condition', 'Volume Bucket'
]


def load_data():
    """Load cleaned data and split into train/test."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(project_root, 'data', 'processed', 'cleaned_data.csv')
    output_dir = os.path.join(project_root, 'outputs')

    df = pd.read_csv(path)
    print(f"  Loaded data: {df.shape}")

    X = df.drop(['at_risk', 'excess_readmission_ratio', 'expected_readmission_rate', 'number_of_readmissions', 'readmission_gap', 'readmission_burden'], axis=1)
    y = df['at_risk']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"  Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    print(f"  Target distribution (train): {y_train.value_counts().to_dict()}")
    print(f"  Target distribution (test):  {y_test.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test, output_dir


def train_decision_tree(X_train, y_train):
    """Train a Decision Tree (max_depth=5 for interpretability)."""
    print("\n" + "-" * 50)
    print("  Training Decision Tree (max_depth=5)...")
    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    print("  Done.")
    return dt


def train_random_forest(X_train, y_train):
    """Train a Random Forest classifier."""
    print("\n" + "-" * 50)
    print("  Training Random Forest (300 estimators, max_depth=10)...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    )
    rf.fit(X_train, y_train)
    print("  Done.")
    return rf


def train_xgboost(X_train, y_train):
    """Train an XGBoost classifier."""
    if not HAS_XGBOOST:
        return None
    print("\n" + "-" * 50)
    print("  Training XGBoost (300 estimators, lr=0.05, max_depth=6)...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss',
        verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    print("  Done.")
    return xgb_model


def evaluate_model(model, name, X_test, y_test):
    """Evaluate a model and return metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n{'=' * 50}")
    print(f"  {name} Results")
    print(f"{'=' * 50}")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'At-Risk']))
    print(f"  ROC AUC: {auc:.4f}")

    return {
        'name': name,
        'model': model,
        'y_pred': y_pred,
        'y_prob': y_prob,
        'auc': auc,
        'fpr': roc_curve(y_test, y_prob)[0],
        'tpr': roc_curve(y_test, y_prob)[1]
    }


def plot_decision_tree_diagram(dt, output_dir):
    """Generate the decision tree structure diagram."""
    print("\n  Generating decision tree diagram...")
    fig, ax = plt.subplots(figsize=(28, 14))
    plot_tree(
        dt,
        feature_names=SHORT_FEATURE_NAMES,
        class_names=['Safe', 'At-Risk'],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
        proportion=True,
        impurity=True
    )
    ax.set_title('Decision Tree Structure (max_depth=5)', fontsize=16, fontweight='bold')
    path = os.path.join(output_dir, 'decision_tree_diagram.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def plot_feature_importance_comparison(results, output_dir):
    """Side-by-side feature importance for all models."""
    print("\n  Generating feature importance comparison...")

    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 8))
    if n_models == 1:
        axes = [axes]

    colors_list = [
        sns.color_palette('Blues_d', 10),
        sns.color_palette('Greens_d', 10),
        sns.color_palette('Reds_d', 10)
    ]

    for i, (res, colors) in enumerate(zip(results, colors_list)):
        ax = axes[i]
        importances = res['model'].feature_importances_
        idx = np.argsort(importances)

        ax.barh(
            [SHORT_FEATURE_NAMES[j] for j in idx],
            importances[idx],
            color=[colors[j % len(colors)] for j in range(len(idx))],
            edgecolor='white'
        )
        ax.set_title(f"{res['name']}\n(AUC: {res['auc']:.4f})",
                      fontsize=13, fontweight='bold')
        ax.set_xlabel('Feature Importance', fontsize=11)

    fig.suptitle('Feature Importance Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'feature_importance_comparison.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def plot_roc_curves(results, y_test, output_dir):
    """ROC curves for all models on same axes."""
    print("\n  Generating ROC curve comparison...")
    fig, ax = plt.subplots(figsize=(9, 7))

    colors = ['#3498db', '#2ecc71', '#e74c3c']
    for i, res in enumerate(results):
        ax.plot(res['fpr'], res['tpr'],
                color=colors[i % len(colors)],
                linewidth=2.5,
                label=f"{res['name']} (AUC = {res['auc']:.4f})")

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random (AUC = 0.5)')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve Comparison', fontsize=16, fontweight='bold')
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'roc_curve.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def plot_confusion_matrix(best_result, y_test, output_dir):
    """Confusion matrix heatmap for the best model."""
    print(f"\n  Generating confusion matrix ({best_result['name']})...")
    fig, ax = plt.subplots(figsize=(8, 6))

    cm = confusion_matrix(y_test, best_result['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['Safe', 'At-Risk'])
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title(f"Confusion Matrix - {best_result['name']}\n(AUC: {best_result['auc']:.4f})",
                  fontsize=14, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(output_dir, 'confusion_matrix.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def plot_shap_visualizations(best_result, X_test, y_test, output_dir):
    """Generate SHAP summary and waterfall plots."""
    if not HAS_SHAP:
        print("  Skipping SHAP (not installed)")
        return

    print(f"\n  Generating SHAP visualizations ({best_result['name']})...")

    model = best_result['model']

    # Use TreeExplainer for tree-based models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Handle different SHAP output formats:
    # - XGBoost binary: returns 2D array (n_samples, n_features)
    # - RF/DT binary: returns list of 2 arrays [class0, class1] or 3D array
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]  # Class 1 (at-risk)
        base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
    elif shap_values.ndim == 3:
        shap_vals = shap_values[:, :, 1]  # 3D array: (samples, features, classes)
        base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
    else:
        shap_vals = shap_values
        base_val = explainer.expected_value if not isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value[1]

    # SHAP Summary Plot
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_vals,
        X_test,
        feature_names=SHORT_FEATURE_NAMES,
        show=False,
        plot_size=None
    )
    plt.title(f'SHAP Feature Impact - {best_result["name"]}',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(output_dir, 'shap_summary.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close('all')
    print(f"  ✓ Saved: {path}")

    # SHAP Waterfall Plot (highest risk hospital)
    risk_scores = best_result['y_prob']
    highest_risk_idx = np.argmax(risk_scores)

    # Build a 1D explanation for the single highest-risk sample
    waterfall_vals = shap_vals[highest_risk_idx]
    # Ensure 1D
    if waterfall_vals.ndim > 1:
        waterfall_vals = waterfall_vals[:, 1] if waterfall_vals.shape[1] == 2 else waterfall_vals.ravel()

    explanation = shap.Explanation(
        values=waterfall_vals,
        base_values=float(base_val),
        data=X_test.iloc[highest_risk_idx].values,
        feature_names=SHORT_FEATURE_NAMES
    )
    fig = plt.figure(figsize=(10, 7))
    shap.plots.waterfall(explanation, show=False)
    plt.title(f'SHAP Waterfall - Highest Risk Hospital\n(Risk Score: {risk_scores[highest_risk_idx]:.4f})',
              fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(output_dir, 'shap_waterfall.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close('all')
    print(f"  ✓ Saved: {path}")


def plot_risk_distribution(best_result, output_dir):
    """Histogram of risk scores colored by risk level."""
    print(f"\n  Generating risk score distribution...")
    fig, ax = plt.subplots(figsize=(10, 6))

    scores = best_result['y_prob']

    # Assign risk levels
    low = scores[scores < 0.4]
    medium = scores[(scores >= 0.4) & (scores < 0.65)]
    high = scores[scores >= 0.65]

    ax.hist(low, bins=30, color='#2ecc71', alpha=0.85, label=f'Low (<0.4): {len(low):,}', edgecolor='white')
    ax.hist(medium, bins=30, color='#f39c12', alpha=0.85, label=f'Medium (0.4-0.65): {len(medium):,}', edgecolor='white')
    ax.hist(high, bins=30, color='#e74c3c', alpha=0.85, label=f'High (>0.65): {len(high):,}', edgecolor='white')

    ax.axvline(x=0.4, color='orange', linestyle='--', linewidth=1.5)
    ax.axvline(x=0.65, color='red', linestyle='--', linewidth=1.5)
    ax.axvline(x=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.7, label='Decision Boundary (0.5)')

    ax.set_title(f'Risk Score Distribution - {best_result["name"]}',
                  fontsize=14, fontweight='bold')
    ax.set_xlabel('Risk Score (Probability)', fontsize=12)
    ax.set_ylabel('Number of Hospitals', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'risk_score_distribution.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def plot_feature_correlation(X_train, output_dir):
    """Feature correlation heatmap."""
    print("\n  Generating feature correlation heatmap...")
    fig, ax = plt.subplots(figsize=(10, 8))

    corr = X_train.copy()
    corr.columns = SHORT_FEATURE_NAMES
    corr_matrix = corr.corr()

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt='.2f',
        cmap='coolwarm', center=0, square=True, linewidths=0.5,
        ax=ax, cbar_kws={'shrink': 0.8}
    )
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')

    plt.tight_layout()
    path = os.path.join(output_dir, 'feature_correlation_heatmap.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def save_predictions(best_result, X_test, y_test, output_dir):
    """Save predictions CSV with risk levels."""
    print("\n  Saving predictions CSV...")

    pred_df = X_test.copy()
    pred_df['actual'] = y_test.values
    pred_df['predicted'] = best_result['y_pred']
    pred_df['risk_score'] = best_result['y_prob']

    # Risk levels
    pred_df['risk_level'] = pd.cut(
        pred_df['risk_score'],
        bins=[0, 0.4, 0.65, 1.0],
        labels=['Low', 'Medium', 'High'],
        include_lowest=True
    )

    path = os.path.join(output_dir, 'predictions.csv')
    pred_df.to_csv(path, index=False)
    print(f"  ✓ Saved: {path}")
    print(f"  Shape: {pred_df.shape}")
    print(f"  Risk level distribution:")
    for level in ['Low', 'Medium', 'High']:
        count = (pred_df['risk_level'] == level).sum()
        print(f"    {level}: {count:,}")

    return pred_df


def save_models(results, output_dir):
    """Save all trained models."""
    print("\n  Saving models...")
    for res in results:
        name_slug = res['name'].lower().replace(' ', '_')
        path = os.path.join(output_dir, f'{name_slug}_model.pkl')
        joblib.dump(res['model'], path)
        print(f"  ✓ Saved: {path}")


def print_final_summary(X_train, X_test, results, best_result, viz_count):
    """Print comprehensive final summary."""
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"  Training rows:      {X_train.shape[0]:,}")
    print(f"  Test rows:          {X_test.shape[0]:,}")
    print(f"  Features:           {X_train.shape[1]}")
    print()

    print("  Model Performance (ROC AUC):")
    for res in results:
        marker = " <-- BEST" if res['name'] == best_result['name'] else ""
        print(f"    {res['name']:25s} AUC = {res['auc']:.4f}{marker}")

    print()
    print(f"  Best model:         {best_result['name']}")
    print(f"  Best AUC:           {best_result['auc']:.4f}")

    # How much better
    aucs = [r['auc'] for r in results]
    second_best = sorted(aucs, reverse=True)[1] if len(aucs) > 1 else 0
    improvement = best_result['auc'] - second_best
    print(f"  Margin over 2nd:    +{improvement:.4f}")

    print(f"  Visualizations:     {viz_count}")
    print(f"  Predictions saved:  outputs/predictions.csv")
    print("\n✓ MODEL TRAINING COMPLETE")


def main():
    """Main model training pipeline."""
    print("=" * 60)
    print("MODEL TRAINING PIPELINE")
    print("=" * 60)

    # Load and split
    X_train, X_test, y_train, y_test, output_dir = load_data()

    # Train models
    print("\n" + "=" * 60)
    print("TRAINING MODELS")
    print("=" * 60)

    dt = train_decision_tree(X_train, y_train)
    rf = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    # Evaluate
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    results = []
    results.append(evaluate_model(dt, 'Decision Tree', X_test, y_test))
    results.append(evaluate_model(rf, 'Random Forest', X_test, y_test))
    if xgb_model:
        results.append(evaluate_model(xgb_model, 'XGBoost', X_test, y_test))

    # Find best model (prefer XGBoost > Random Forest > Decision Tree when AUCs tie)
    model_priority = {'XGBoost': 3, 'Random Forest': 2, 'Decision Tree': 1}
    best_result = max(results, key=lambda r: (r['auc'], model_priority.get(r['name'], 0)))
    print(f"\n  >> Best model: {best_result['name']} (AUC = {best_result['auc']:.4f})")

    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    viz_count = 0

    plot_decision_tree_diagram(dt, output_dir)
    viz_count += 1

    plot_feature_importance_comparison(results, output_dir)
    viz_count += 1

    plot_roc_curves(results, y_test, output_dir)
    viz_count += 1

    plot_confusion_matrix(best_result, y_test, output_dir)
    viz_count += 1

    plot_shap_visualizations(best_result, X_test, y_test, output_dir)
    viz_count += 2  # summary + waterfall

    plot_risk_distribution(best_result, output_dir)
    viz_count += 1

    plot_feature_correlation(X_train, output_dir)
    viz_count += 1

    # Save predictions and models
    print("\n" + "=" * 60)
    print("SAVING OUTPUTS")
    print("=" * 60)

    save_predictions(best_result, X_test, y_test, output_dir)
    save_models(results, output_dir)

    # Final summary
    print_final_summary(X_train, X_test, results, best_result, viz_count)

    # Confirmation checklist
    print("\n" + "=" * 60)
    print("CONFIRMATION CHECKLIST")
    print("=" * 60)
    checks = [
        ("Decision Tree trained and saved", True),
        ("Random Forest trained and saved", True),
        ("XGBoost trained and saved", HAS_XGBOOST),
        ("Decision tree diagram saved", os.path.exists(os.path.join(output_dir, 'decision_tree_diagram.png'))),
        ("Feature importance comparison saved", os.path.exists(os.path.join(output_dir, 'feature_importance_comparison.png'))),
        ("ROC curve saved", os.path.exists(os.path.join(output_dir, 'roc_curve.png'))),
        ("Confusion matrix saved", os.path.exists(os.path.join(output_dir, 'confusion_matrix.png'))),
        ("SHAP summary plot saved", os.path.exists(os.path.join(output_dir, 'shap_summary.png'))),
        ("SHAP waterfall plot saved", os.path.exists(os.path.join(output_dir, 'shap_waterfall.png'))),
        ("Feature correlation heatmap saved", os.path.exists(os.path.join(output_dir, 'feature_correlation_heatmap.png'))),
        ("Risk score distribution saved", os.path.exists(os.path.join(output_dir, 'risk_score_distribution.png'))),
        ("predictions.csv saved", os.path.exists(os.path.join(output_dir, 'predictions.csv'))),
    ]
    for label, status in checks:
        tag = "✓" if status else "[SKIP]"
        print(f"  {tag} {label}")


if __name__ == '__main__':
    main()
