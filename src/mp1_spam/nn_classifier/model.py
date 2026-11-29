"""Keras TextVectorization + Embedding + GlobalAveragePooling1D Spam Classifier."""

from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_spam_classifier(
    train_texts: np.ndarray,
    max_tokens: int = 10000,
    max_length: int = 120,
    embedding_dim: int = 64,
) -> tuple[keras.Model, layers.TextVectorization]:
    """Adapt TextVectorization on training texts and build a binary spam classifier."""
    vectorizer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=max_length,
    )
    vectorizer.adapt(train_texts)

    inputs = keras.Input(shape=(1,), dtype=tf.string, name="sms_text")
    x = vectorizer(inputs)
    x = layers.Embedding(input_dim=max_tokens, output_dim=embedding_dim, name="embedding")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="spam_prob")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="sms_spam_classifier")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model, vectorizer


def load_saved_classifier(model_path: str | Path) -> keras.Model:
    """Load a saved .keras spam classifier model."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved Keras model not found: {path}")
    return keras.models.load_model(path)


def predict_spam_nn(model: keras.Model, text: str) -> tuple[str, float]:
    """Return ('Spam' | 'Ham', probability) for a single SMS string."""
    prob = float(model.predict(tf.constant([[text]]), verbose=0)[0][0])
    label = "Spam" if prob >= 0.5 else "Ham"
    return label, prob
