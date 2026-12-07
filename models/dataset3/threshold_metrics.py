"""Threshold selection on validation data and fixed-threshold evaluation.

Candidates reproduce the legacy unique-score rank grid. Exact objective ties choose
the smallest candidate. Test evaluation must only call metrics_at_threshold.
"""
import numpy as np


def _arrays(labels, scores):
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    if not labels.size or labels.size != scores.size:
        raise ValueError("labels/scores must be nonempty with matching lengths")
    if not np.all(np.isin(labels, [0, 1])) or not np.all(np.isfinite(scores)):
        raise ValueError("Expected binary labels and finite scores")
    return labels.astype(np.int64), scores


def metrics_at_threshold(labels, scores, threshold, digits=4):
    """Return Accuracy, Precision, Recall, F1 using a supplied frozen threshold."""
    labels, scores = _arrays(labels, scores)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    prediction = scores >= threshold
    tp = np.count_nonzero(prediction & (labels == 1))
    fp = np.count_nonzero(prediction & (labels == 0))
    fn = np.count_nonzero(~prediction & (labels == 1))
    tn = labels.size - tp - fp - fn
    values = [
        (tp + tn) / labels.size,
        tp / (tp + fp) if tp + fp else 0.0,
        tp / (tp + fn) if tp + fn else 0.0,
        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    ]
    return [float(v) if digits is None else round(float(v), digits) for v in values]


def select_metric_threshold(validation_labels, validation_scores,
                            objective="F1", threshold_steps=1000):
    """Maximize named objective using validation labels and scores only."""
    labels, scores = _arrays(validation_labels, validation_scores)
    objective = objective.lower()
    if objective not in {"accuracy", "precision", "recall", "f1"}:
        raise ValueError("unsupported objective")
    if threshold_steps < 2:
        raise ValueError("threshold_steps must be >= 2")
    unique = np.unique(scores)
    candidates = unique[(len(unique) * np.arange(1, threshold_steps) / threshold_steps).astype(int)]
    order = np.argsort(scores)
    prefix = np.concatenate(([0], np.cumsum(labels[order])))
    cuts = np.searchsorted(scores[order], candidates, side="left")
    fn = prefix[cuts]; tn = cuts - fn
    tp = labels.sum() - fn; fp = labels.size - cuts - tp
    if objective == "accuracy": values = (tp + tn) / labels.size
    elif objective == "precision": values = np.divide(tp, tp+fp, out=np.zeros_like(tp,dtype=float), where=(tp+fp)!=0)
    elif objective == "recall":
        if not labels.sum(): raise ValueError("recall needs positive validation labels")
        values = tp / labels.sum()
    else:
        denom=2*tp+fp+fn
        values=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom!=0)
    return float(candidates[np.argmax(values)])
