import numpy as np
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)


def compute_metrics(y_true, y_pred, num_classes):
    """Accuracy plus macro-F1.

    Macro-F1 is the metric that matters here: it weights every class equally,
    so a model that quietly ignores a rare species cannot hide behind a high
    overall accuracy. When the rare species is the pathogen, that distinction
    is the whole point.
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred) * 100,
        'macro_f1': f1_score(y_true, y_pred, average='macro',
                             labels=list(range(num_classes)),
                             zero_division=0) * 100,
        'weighted_f1': f1_score(y_true, y_pred, average='weighted',
                                zero_division=0) * 100,
    }


def per_class_f1(y_true, y_pred, num_classes):
    return f1_score(y_true, y_pred, average=None,
                    labels=list(range(num_classes)), zero_division=0) * 100


def topk_accuracy(probs, y_true, k=3):
    topk = np.argsort(-probs, axis=1)[:, :k]
    hits = [y in row for y, row in zip(y_true, topk)]
    return float(np.mean(hits)) * 100


def expected_calibration_error(probs, y_true, n_bins=15):
    """Gap between stated confidence and observed accuracy.

    The tier logic keys off a confidence threshold, so a model that says 0.95
    when it is right 0.60 of the time will hand out confident wrong verdicts.
    ECE is how that gets caught.
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == np.asarray(y_true)).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.mean() * abs(accuracies[mask].mean() - confidences[mask].mean()))
    return float(ece)


def energy_score(logits, temperature=1.0):
    """Free-energy OOD score; higher means further from the training data.

    Softmax confidence alone is a poor out-of-distribution signal because it is
    normalised: a garbage input still produces one class near 1.0. Energy uses
    the unnormalised logit magnitudes, which do collapse for inputs the model
    has no basis for.
    """
    logits = np.asarray(logits, dtype=np.float64)
    return -temperature * np.log(np.exp(logits / temperature).sum(axis=-1))


def full_report(y_true, y_pred, class_names):
    return classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0, digits=3,
    )


def confusion(y_true, y_pred, num_classes):
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
