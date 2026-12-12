import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from .config import ARTIFACTS_DIR, CLASS_NAMES


def save_training_curves(history):
    values = {key: [float(v) for v in vals] for key, vals in history.history.items()}
    (ARTIFACTS_DIR / "training_history.json").write_text(json.dumps(values, indent=2), encoding="utf-8")
    epochs = range(1, len(values["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, values["accuracy"], label="Training")
    axes[0].plot(epochs, values["val_accuracy"], label="Validation")
    axes[0].set(title="Model accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()
    axes[1].plot(epochs, values["loss"], label="Training")
    axes[1].plot(epochs, values["val_loss"], label="Validation")
    axes[1].set(title="Model loss", xlabel="Epoch", ylabel="Loss")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "training_history.png", dpi=160)
    plt.close(fig)


def evaluate_model(model, test_ds, y_test):
    predictions = np.argmax(model.predict(test_ds, verbose=1), axis=1)
    report = classification_report(y_test, predictions, target_names=CLASS_NAMES, digits=4, zero_division=0)
    (ARTIFACTS_DIR / "classification_report.txt").write_text(
        "CIFAR-10 Test Classification Report\n" + "=" * 40 + "\n" + report, encoding="utf-8")

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("CIFAR-10 Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="macro", zero_division=0)
    metrics = {"test_accuracy": float(accuracy_score(y_test, predictions)),
               "macro_precision": float(precision), "macro_recall": float(recall),
               "macro_f1_score": float(f1), "test_samples": int(len(y_test))}
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nTest metrics:\n" + json.dumps(metrics, indent=2))
    print(f"Detailed report: {ARTIFACTS_DIR / 'classification_report.txt'}")
