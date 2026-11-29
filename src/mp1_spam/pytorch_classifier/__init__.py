"""PyTorch SMS Spam Classifier (Part A PyTorch parity)."""

from .model import (
    PyTorchSpamClassifier,
    build_vocab,
    encode_texts,
    load_pytorch_checkpoint,
    predict_spam_pytorch,
    save_pytorch_checkpoint,
)

__all__ = [
    "PyTorchSpamClassifier",
    "build_vocab",
    "encode_texts",
    "load_pytorch_checkpoint",
    "predict_spam_pytorch",
    "save_pytorch_checkpoint",
]
