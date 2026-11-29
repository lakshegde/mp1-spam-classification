"""Training curves and 2D PCA embedding visualizations for the Spam Classifier."""

from pathlib import Path

import matplotlib
import numpy as np
from sklearn.decomposition import PCA
from tensorflow import keras

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_training_curves(history: keras.callbacks.History, output_path: str | Path) -> Path:
    """Save loss and accuracy curves from Keras training history."""
    hist = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(hist.get("loss", []), label="Train Loss")
    axes[0].plot(hist.get("val_loss", []), label="Val Loss")
    axes[0].set_title("Binary Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(hist.get("accuracy", []), label="Train Acc")
    axes[1].plot(hist.get("val_accuracy", []), label="Val Acc")
    axes[1].set_title("Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_embedding_pca_plot(
    model: keras.Model,
    vocabulary: list[str],
    words: list[str],
    output_path: str | Path,
    title: str = "2D PCA of SMS Word Embeddings",
    seed: int = 42,
) -> Path:
    """Project the embedding layer weights to 2D via PCA and save a labeled scatter plot."""
    weights: np.ndarray = model.get_layer("embedding").get_weights()[0]
    reduced = PCA(n_components=2, random_state=seed).fit_transform(weights)
    vocab_index = {w: i for i, w in enumerate(vocabulary)}

    fig, ax = plt.subplots(figsize=(9, 6))
    for word in words:
        if not word or word not in vocab_index:
            continue
        x, y = reduced[vocab_index[word]]
        ax.scatter(x, y, s=60)
        ax.annotate(word, (x, y), xytext=(5, 3), textcoords="offset points", fontsize=10)

    ax.set_title(title)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.grid(True, alpha=0.3)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
