"""Unit tests for the Keras Neural Network Spam Classifier."""

import numpy as np

from mp1_spam.nn_classifier import build_spam_classifier, predict_spam_nn, save_embedding_pca_plot


def test_build_and_predict_spam_classifier(tmp_path) -> None:
    texts = np.array(
        [
            "free prize winner claim now",
            "hey are we meeting tomorrow",
            "urgent cash reward call now",
            "thanks for the notes",
        ]
    )
    model, vectorizer = build_spam_classifier(
        train_texts=texts,
        max_tokens=100,
        max_length=16,
        embedding_dim=16,
    )
    label, prob = predict_spam_nn(model, "free prize now")
    assert label in ("Spam", "Ham")
    assert 0.0 <= prob <= 1.0

    plot = save_embedding_pca_plot(
        model=model,
        vocabulary=vectorizer.get_vocabulary(),
        words=["free", "prize", "meeting"],
        output_path=tmp_path / "pca.png",
    )
    assert plot.exists()
