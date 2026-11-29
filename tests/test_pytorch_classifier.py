"""Unit tests for the PyTorch SMS Spam Classifier."""

import numpy as np

from mp1_spam.pytorch_classifier import (
    PyTorchSpamClassifier,
    build_vocab,
    encode_texts,
    load_pytorch_checkpoint,
    predict_spam_pytorch,
    save_pytorch_checkpoint,
)


def test_pytorch_spam_classifier_save_load_and_predict(tmp_path) -> None:
    texts = np.array(["free prize winner now", "hey meeting at 5pm"])
    vocab = build_vocab(texts, max_tokens=50)
    ids = encode_texts(texts, vocab, max_length=12)
    assert ids.shape == (2, 12)

    model = PyTorchSpamClassifier(vocab_size=len(vocab), embedding_dim=16, max_length=12)
    ckpt = save_pytorch_checkpoint(model, vocab, tmp_path / "spam.pt")
    loaded_model, loaded_vocab = load_pytorch_checkpoint(ckpt)

    label, prob = predict_spam_pytorch(loaded_model, loaded_vocab, "free prize now")
    assert label in ("Spam", "Ham")
    assert 0.0 <= prob <= 1.0
