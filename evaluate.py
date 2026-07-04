"""
evaluate.py
-----------
Evaluation utilities for the Stroke Prediction project.
Produces metrics, plots, and threshold analysis.

Usage:
    from src.evaluate import evaluate_model, threshold_sweep, plot_roc_pr, plot_confusion
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    precision_score, recall_score, f1_score
)


def evaluate_model(model, X_test, y_test, threshold=0.5, model_name="Model"):
    """
    Full evaluation on the test set.

    Prints classification report, confusion matrix, and ROC AUC.
    Returns predicted probabilities and binary predictions.
    """
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    print(f"\n{'='*55}")
    print(f" {model_name} — Test Set (threshold={threshold})")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, digits=3,
                                target_names=["No Stroke", "Stroke"]))
    print(f"ROC AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    return y_prob, y_pred


def threshold_sweep(y_test, y_prob, thresholds=None):
    """
    Print precision, recall, F1 across a range of thresholds.

    In healthcare: lower threshold → higher recall (catch more strokes)
    at the cost of more false positives.
    """
    if thresholds is None:
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

    print(f"\n{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 43)
    for t in thresholds:
        pred_t = (y_prob >= t).astype(int)
        p = precision_score(y_test, pred_t, zero_division=0)
        r = recall_score(y_test, pred_t, zero_division=0)
        f = f1_score(y_test, pred_t, zero_division=0)
        print(f"{t:>10.1f} {p:>10.3f} {r:>10.3f} {f:>10.3f}")

    print("\n🟡 For healthcare: lower threshold ↑ recall (fewer missed strokes).")
    print("   Recommended operating point: 0.3 to balance sensitivity vs. false alarms.")


def plot_roc_pr(y_test, y_prob, save_path=None):
    """Plot ROC curve and Precision-Recall curve side by side."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ROC
    axes[0].plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Random")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()

    # Precision-Recall
    axes[1].plot(rec, prec, color="coral", lw=2)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")

    plt.suptitle("Final Model — Test Set Evaluation", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


def plot_confusion(y_test, y_pred, save_path=None):
    """Plot a labelled confusion matrix heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Stroke", "Stroke"],
                yticklabels=["No Stroke", "Stroke"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Final Model")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


def plot_learning_curves(history, title="Model", save_path=None):
    """Plot loss, recall, and precision learning curves from a Keras history object."""
    h = history.history
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(h["loss"], label="train")
    axes[0].plot(h["val_loss"], label="val")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(h["recall"], label="train")
    axes[1].plot(h["val_recall"], label="val")
    axes[1].set_title("Recall"); axes[1].set_xlabel("Epoch"); axes[1].legend()

    axes[2].plot(h["precision"], label="train")
    axes[2].plot(h["val_precision"], label="val")
    axes[2].set_title("Precision"); axes[2].set_xlabel("Epoch"); axes[2].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


def compare_baselines(y_test, logreg_prob, nn_prob, dummy_prob=None):
    """Print a side-by-side ROC AUC comparison of all models."""
    print("\n=== Model Comparison (ROC AUC) ===")
    if dummy_prob is not None:
        print(f"  Majority baseline:   {roc_auc_score(y_test, dummy_prob):.3f}  (should be ~0.500)")
    print(f"  Logistic Regression: {roc_auc_score(y_test, logreg_prob):.3f}")
    print(f"  Neural Network:      {roc_auc_score(y_test, nn_prob):.3f}")
    print("\n🟡 Neural network is justified only if it meaningfully beats logistic regression.")
