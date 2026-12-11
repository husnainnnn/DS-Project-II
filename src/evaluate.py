import numpy as np
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, log_loss, brier_score_loss)


def score_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        'roc_auc': roc_auc_score(y_true, y_prob),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'log_loss': log_loss(y_true, y_prob),
        'brier': brier_score_loss(y_true, y_prob),
    }


def tune_threshold(y_true, y_prob):
    thresholds = np.arange(0.05, 0.96, 0.01)
    f1_scores = [f1_score(y_true, y_prob >= t, zero_division=0) for t in thresholds]
    best_index = int(np.argmax(f1_scores))
    return round(float(thresholds[best_index]), 2)
