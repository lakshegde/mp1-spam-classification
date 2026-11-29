"""Neural Network SMS Spam Classifier (Part A)."""

from .data import load_sms_spam_splits
from .model import build_spam_classifier, load_saved_classifier, predict_spam_nn
from .visualize import save_embedding_pca_plot, save_training_curves

__all__ = [
    "build_spam_classifier",
    "load_saved_classifier",
    "load_sms_spam_splits",
    "predict_spam_nn",
    "save_embedding_pca_plot",
    "save_training_curves",
]
