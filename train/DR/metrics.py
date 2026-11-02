"""Evaluate fixed five-grade predictions and export per-dataset results."""

from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
import torch
from torch.nn import functional as F

from .recording import write_csv, write_json


def classification_metrics(rows):
    if not rows:
        return {"count": 0, "macro_f1": None, "accuracy": None, "auc_ovo": None,
                "auc_unavailable_reason": "The partition is empty."}
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    predictions = np.asarray([row["predicted_grade"] for row in rows], dtype=int)
    probabilities = np.asarray([[row[f"p{i}"] for i in range(5)] for row in rows])
    result = {"count": len(rows), "macro_f1": float(f1_score(labels, predictions, labels=list(range(5)),
                                                          average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(labels, predictions)),
              "confusion_matrix": confusion_matrix(labels, predictions, labels=list(range(5))).tolist(),
              "per_class": classification_report(labels, predictions, labels=list(range(5)),
                                                   output_dict=True, zero_division=0),
              "auc_ovo": None, "auc_unavailable_reason": None}
    if len(set(labels)) < 5:
        result["auc_unavailable_reason"] = "At least one of the five grades is absent."
    else:
        result["auc_ovo"] = float(roc_auc_score(labels, probabilities, labels=list(range(5)), average="macro", multi_class="ovo"))
    return result


def summarize_predictions(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)
    return {"overall": classification_metrics(rows),
            "per_dataset": {domain: classification_metrics(items) for domain, items in grouped.items()}}


def plot_confusion(matrix, path, names):
    matrix = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(5), yticks=range(5), xlabel="Predicted grade", ylabel="Reference grade")
    axis.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    axis.set_yticklabels(names, fontsize=8)
    for i in range(5):
        for j in range(5):
            axis.text(j, i, str(matrix[i, j]), ha="center", va="center",
                      color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def evaluate_model(model, loader, device, output: Path, class_names):
    model.eval()
    rows = []
    loss_sum = 0.0
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            logits = model(images)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Evaluation produced nonfinite logits.")
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            for index, probability in enumerate(probabilities):
                row = {"id": batch["id"][index], "dataset": batch["dataset"][index],
                       "label": int(batch["label"][index]), "predicted_grade": int(probability.argmax())}
                row.update({f"p{i}": float(probability[i]) for i in range(5)})
                rows.append(row)
    results = summarize_predictions(rows)
    results["overall"]["cross_entropy"] = loss_sum / len(rows) if rows else None
    write_json(output / "metrics.json", results)
    write_csv(output / "predictions.csv", rows)
    for domain, scores in [("overall", results["overall"]), *results["per_dataset"].items()]:
        if scores.get("confusion_matrix"):
            plot_confusion(scores["confusion_matrix"], output / f"confusion_{domain}.png", class_names)
    return results


def plot_history(history, path):
    if not history:
        return
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training loss")
    axes[0].set(xlabel="Epoch", ylabel="Loss")
    axes[1].plot(epochs, [row.get("val_macro_f1") for row in history], label="Validation macro-F1")
    axes[1].set(xlabel="Epoch", ylabel="Macro-F1", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)
