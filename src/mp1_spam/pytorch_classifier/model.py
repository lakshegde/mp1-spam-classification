"""PyTorch Embedding + GlobalAveragePooling + Linear SMS Spam Classifier."""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def build_vocab(texts: list[str] | np.ndarray, max_tokens: int = 10000) -> dict[str, int]:
    """Build a word-to-index dictionary reserving 0=<PAD> and 1=<UNK>."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(re.findall(r"\b\w+\b", str(text).lower()))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counts.most_common(max(0, max_tokens - 2)):
        vocab[word] = len(vocab)
    return vocab


def encode_texts(
    texts: list[str] | np.ndarray, vocab: dict[str, int], max_length: int = 120
) -> torch.Tensor:
    """Tokenize and pad/truncate texts into a (N, max_length) LongTensor."""
    arr = np.zeros((len(texts), max_length), dtype=np.int64)
    for row, text in enumerate(texts):
        tokens = re.findall(r"\b\w+\b", str(text).lower())[:max_length]
        for col, tok in enumerate(tokens):
            arr[row, col] = vocab.get(tok, 1)
    return torch.from_numpy(arr)


class PyTorchSpamClassifier(nn.Module):
    """PyTorch equivalent of the Keras TextVectorization -> Embedding -> Dense spam classifier."""

    def __init__(self, vocab_size: int, embedding_dim: int = 64, max_length: int = 120) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)
        pooled = embedded.mean(dim=1)
        return self.classifier(pooled)


def save_pytorch_checkpoint(
    model: PyTorchSpamClassifier, vocab: dict[str, int], path: str | Path
) -> Path:
    """Save model state_dict, vocabulary, and architecture config in one .pt file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab,
            "vocab_size": model.vocab_size,
            "embedding_dim": model.embedding_dim,
            "max_length": model.max_length,
        },
        out,
    )
    return out


def load_pytorch_checkpoint(
    path: str | Path,
) -> tuple[PyTorchSpamClassifier, dict[str, int]]:
    """Load a saved PyTorchSpamClassifier and its vocabulary from a .pt checkpoint."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = PyTorchSpamClassifier(
        vocab_size=int(ckpt["vocab_size"]),
        embedding_dim=int(ckpt["embedding_dim"]),
        max_length=int(ckpt["max_length"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["vocab"]


def predict_spam_pytorch(
    model: PyTorchSpamClassifier, vocab: dict[str, int], text: str
) -> tuple[str, float]:
    """Return ('Spam' | 'Ham', probability) for a single SMS string."""
    model.eval()
    with torch.no_grad():
        ids = encode_texts([text], vocab, max_length=model.max_length)
        prob = float(torch.sigmoid(model(ids))[0, 0].item())
    return ("Spam" if prob >= 0.5 else "Ham"), prob
