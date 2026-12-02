"""Fixed-label five-class metrics and reproducible evaluation artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


LABELS = np.arange(5, dtype=np.int64)


def _finite_number(value):
    """Represent undefined metrics as JSON null rather than NaN."""
    return float(value) if np.isfinite(value) else None


def _validated_inputs(y, probabilities):
    """Reject invalid labels or scores instead of silently dropping cases."""
    truth = np.asarray(y)
    scores = np.asarray(probabilities, dtype=np.float64)
    if truth.ndim != 1 or scores.shape != (len(truth), 5):
        raise ValueError("Expected labels (N,) and probabilities (N, 5).")
    if not np.issubdtype(truth.dtype, np.number):
        raise ValueError("Ground-truth labels must be integer grades 0 through 4.")
    if not np.isfinite(truth).all() or not np.isin(truth, LABELS).all():
        raise ValueError("Ground-truth labels must be integer grades 0 through 4.")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Predicted probabilities must be finite values between zero and one.")
    if len(truth) and not np.allclose(scores.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("Each predicted probability row must sum to one.")
    return truth.astype(np.int64), scores


def classification_metrics(y, probabilities) -> dict:
    """Calculate metrics with all five grades retained in macro averages."""
    truth, scores = _validated_inputs(y, probabilities)
    predicted = scores.argmax(axis=1) if len(truth) else np.empty(0, dtype=np.int64)
    matrix = confusion_matrix(truth, predicted, labels=LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=LABELS, zero_division=0
    )
    count = len(truth)
    result = {
        "n": count,
        "accuracy": float(accuracy_score(truth, predicted)) if count else None,
        "macro_f1": float(np.mean(f1)) if count else None,
        "macro_precision": float(np.mean(precision)) if count else None,
        "macro_recall": float(np.mean(recall)) if count else None,
        "quadratic_weighted_kappa": None,
        "qwk": None,
        "kappa": None,
        "macro_ovr_auc": None,
        "cross_entropy": None,
        "confusion_matrix": matrix.tolist(),
        "labels": LABELS.tolist(),
        "per_class": [
            {"label": int(label), "precision": float(precision[label]),
             "recall": float(recall[label]), "f1": float(f1[label]),
             "support": int(support[label])}
            for label in LABELS
        ],
        "macro_definition": "Unweighted mean across the fixed five grades, including absent grades as zero.",
        "auc_note": "Macro one-vs-rest AUC is reported only when all five true grades are present.",
    }
    if not count:
        return result
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        qwk = cohen_kappa_score(truth, predicted, labels=LABELS, weights="quadratic")
        kappa = cohen_kappa_score(truth, predicted, labels=LABELS)
    result["qwk"] = _finite_number(qwk)
    result["quadratic_weighted_kappa"] = result["qwk"]
    result["kappa"] = _finite_number(kappa)
    selected_scores = scores[np.arange(count), truth]
    result["cross_entropy"] = float(-np.log(np.clip(selected_scores, 1e-15, 1.0)).mean())
    if set(truth.tolist()) == set(LABELS.tolist()):
        result["macro_ovr_auc"] = _finite_number(
            roc_auc_score(truth, scores, labels=LABELS, multi_class="ovr", average="macro")
        )
    return result


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _class_names(class_to_label: dict) -> list[str]:
    if (not isinstance(class_to_label, dict) or len(class_to_label) != 5
            or set(class_to_label.values()) != set(range(5))):
        raise ValueError("The saved class mapping must contain five unique grades 0 through 4.")
    return [next(str(name) for name, value in class_to_label.items() if value == label) for label in range(5)]


def _save_confusion(path: Path, matrix, names: list[str], title: str):
    """Render a fixed-order confusion matrix without an interactive backend."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    values = np.asarray(matrix, dtype=np.int64)
    fig, axis = plt.subplots(figsize=(7.2, 6.2))
    try:
        rendered = axis.imshow(values, cmap="Blues", vmin=0)
        fig.colorbar(rendered, ax=axis, fraction=0.046, pad=0.04)
        ticks = [f"{index}: {name}" for index, name in enumerate(names)]
        axis.set(xticks=range(5), yticks=range(5), xticklabels=ticks, yticklabels=ticks,
                 xlabel="Predicted grade", ylabel="True grade", title=title)
        plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
        threshold = values.max() / 2 if values.size else 0
        for row in range(5):
            for col in range(5):
                axis.text(col, row, str(values[row, col]), ha="center", va="center",
                          color="white" if values[row, col] > threshold else "black")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def save_evaluation(directory: Path, rows: list[dict], probabilities,
                    class_to_label: dict, name: str) -> dict:
    """Save overall and per-source metrics plus exact per-image predictions."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Evaluation names may contain only letters, numbers, underscores and hyphens.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = _class_names(class_to_label)
    truth, scores = _validated_inputs(np.asarray([row["label"] for row in rows], dtype=np.int64), probabilities)
    predicted = scores.argmax(axis=1) if len(rows) else np.empty(0, dtype=np.int64)
    overall = classification_metrics(truth, scores)
    domains = sorted({str(row["domain"]) for row in rows})
    by_domain = {}
    for domain in domains:
        mask = np.asarray([str(row["domain"]) == domain for row in rows], dtype=bool)
        by_domain[domain] = classification_metrics(truth[mask], scores[mask])
    payload = {"name": name, "class_to_label": class_to_label,
               "overall": overall, "by_domain": by_domain,
               "score_meaning": "Softmax class scores, not calibrated clinical risk probabilities."}
    _write_json(directory / f"{name}_metrics.json", payload)

    prediction_fields = ["id", "domain", "image_path", "patient_group_id", "source_image_id",
                         "image_sha256", "true_label", "true_class_name", "predicted_label",
                         "predicted_class_name", "correct"] + [f"p{label}" for label in range(5)]
    with (directory / f"{name}_predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=prediction_fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            item = {field: row.get(field) for field in prediction_fields[:6]}
            item.update(true_label=int(truth[index]), true_class_name=names[truth[index]],
                        predicted_label=int(predicted[index]), predicted_class_name=names[predicted[index]],
                        correct=bool(truth[index] == predicted[index]))
            item.update({f"p{label}": float(scores[index, label]) for label in range(5)})
            writer.writerow(item)

    with (directory / f"{name}_confusion.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_grade / predicted_grade"] + [f"{i}:{names[i]}" for i in range(5)])
        for label, values in enumerate(overall["confusion_matrix"]):
            writer.writerow([f"{label}:{names[label]}"] + values)
    _save_confusion(directory / f"{name}_confusion.png", overall["confusion_matrix"], names, name)

    domain_fields = ["domain", "n", "accuracy", "macro_f1", "qwk", "macro_ovr_auc"]
    domain_fields += [f"recall_{label}" for label in range(5)]
    with (directory / f"{name}_per_domain.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=domain_fields)
        writer.writeheader()
        for domain, metrics in by_domain.items():
            item = {key: metrics[key] for key in domain_fields[1:6]}
            item["domain"] = domain
            item.update({f"recall_{label}": metrics["per_class"][label]["recall"] for label in range(5)})
            writer.writerow(item)
    return payload
