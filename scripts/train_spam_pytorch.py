"""CLI entrypoint to train the PyTorch SMS Spam Classifier (Part A PyTorch parity)."""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset

from mp1_spam.nn_classifier.data import load_sms_spam_splits
from mp1_spam.pytorch_classifier import (
    PyTorchSpamClassifier,
    build_vocab,
    encode_texts,
    save_pytorch_checkpoint,
)
from mp1_spam.utils import load_yaml_config, set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch SMS Spam Classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/spam_classifier.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    torch.manual_seed(seed)

    nn_cfg = cfg.get("nn", {})
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_sms_spam_splits(
        data_dir=cfg.get("data_dir", "data"),
        val_split=float(nn_cfg.get("val_split", 0.15)),
        test_split=float(nn_cfg.get("test_split", 0.15)),
        seed=seed,
    )

    max_tokens = int(nn_cfg.get("max_tokens", 10000))
    max_length = int(nn_cfg.get("max_length", 120))
    embedding_dim = int(nn_cfg.get("embedding_dim", 64))
    batch_size = int(nn_cfg.get("batch_size", 32))
    epochs = args.epochs if args.epochs is not None else int(nn_cfg.get("epochs", 10))

    vocab = build_vocab(x_train, max_tokens=max_tokens)
    train_ds = TensorDataset(
        encode_texts(x_train, vocab, max_length),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    val_x = encode_texts(x_val, vocab, max_length)
    val_y = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    test_x = encode_texts(x_test, vocab, max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    model = PyTorchSpamClassifier(
        vocab_size=len(vocab), embedding_dim=embedding_dim, max_length=max_length
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_loss = float("inf")
    out_path = Path("models/spam_classifier_pytorch.pt")

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = float(criterion(val_logits, val_y).item())
            val_acc = float(((torch.sigmoid(val_logits) >= 0.5).float() == val_y).float().mean())
        print(f"Epoch {epoch + 1:02d}/{epochs} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_pytorch_checkpoint(model, vocab, out_path)

    best_model, _ = (model, vocab)
    best_model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(best_model(test_x)).squeeze(1).numpy()
    preds = (probs >= 0.5).astype(int)
    print("\nPyTorch Test Classification Report:")
    print(classification_report(y_test.astype(int), preds, target_names=["Ham", "Spam"]))
    print(f"Saved PyTorch checkpoint to {out_path}")


if __name__ == "__main__":
    main()
