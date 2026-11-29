"""SMS Spam Collection dataset loader and train/val/test splitter."""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

UCI_SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_sms_spam_splits(
    data_dir: str | Path = "data",
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Load SMS Spam Collection (downloading from UCI if needed) and return stratified splits."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    tsv_path = root / "SMSSpamCollection"

    if not tsv_path.exists():
        print(f"Downloading SMS Spam Collection from {UCI_SMS_SPAM_URL}...")
        with urllib.request.urlopen(UCI_SMS_SPAM_URL) as resp:
            zbytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            zf.extract("SMSSpamCollection", path=root)

    df = pd.read_csv(tsv_path, sep="\t", header=None, names=["label", "text"])
    texts = df["text"].astype(str).to_numpy()
    labels = (df["label"].str.strip().str.lower() == "spam").astype(np.float32).to_numpy()

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        texts, labels, test_size=test_split, stratify=labels, random_state=seed
    )
    rel_val = val_split / (1.0 - test_split)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=rel_val, stratify=y_train_val, random_state=seed
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
