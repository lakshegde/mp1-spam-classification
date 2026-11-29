"""CLI entrypoint to train the Keras Spam Classifier (Part A) and save PCA/loss plots."""

import argparse
from pathlib import Path

from sklearn.metrics import classification_report
from tensorflow import keras

from mp1_spam.nn_classifier import (
    build_spam_classifier,
    load_sms_spam_splits,
    save_embedding_pca_plot,
    save_training_curves,
)
from mp1_spam.utils import load_yaml_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Keras SMS Spam Classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/spam_classifier.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    nn_cfg = cfg.get("nn", {})
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_sms_spam_splits(
        data_dir=cfg.get("data_dir", "data"),
        val_split=float(nn_cfg.get("val_split", 0.15)),
        test_split=float(nn_cfg.get("test_split", 0.15)),
        seed=seed,
    )

    model, vectorizer = build_spam_classifier(
        train_texts=x_train,
        max_tokens=int(nn_cfg.get("max_tokens", 10000)),
        max_length=int(nn_cfg.get("max_length", 120)),
        embedding_dim=int(nn_cfg.get("embedding_dim", 64)),
    )
    vocab = vectorizer.get_vocabulary()
    probe_words = list(nn_cfg.get("probe_words", ["free", "win", "hello", "thanks"]))
    artifacts_dir = Path(cfg.get("artifacts_dir", "artifacts"))

    save_embedding_pca_plot(
        model,
        vocab,
        probe_words,
        artifacts_dir / "embeddings_untrained_pca.png",
        title="Untrained SMS Embeddings (2D PCA)",
        seed=seed,
    )

    model_path = Path(cfg.get("model_path", "models/spam_classifier_model.keras"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs if args.epochs is not None else int(nn_cfg.get("epochs", 10))

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        batch_size=int(nn_cfg.get("batch_size", 32)),
        epochs=epochs,
        callbacks=[keras.callbacks.ModelCheckpoint(str(model_path), save_best_only=True)],
    )

    save_training_curves(history, artifacts_dir / "training_curves.png")
    save_embedding_pca_plot(
        model,
        vocab,
        probe_words,
        artifacts_dir / "embeddings_trained_pca.png",
        title="Trained SMS Embeddings (2D PCA)",
        seed=seed,
    )

    probs = model.predict(x_test, verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)
    print("\nTest Classification Report:")
    print(classification_report(y_test.astype(int), preds, target_names=["Ham", "Spam"]))
    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
