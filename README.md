# MP1: Multi-Backend SMS Spam Classification

End-to-end SMS Spam Classification system comparing a **trained Keras Neural Network** (Part A) against **cloud & local LLMs** (**Groq API** and **Ollama**) via an interactive **Gradio** web interface (Part B).

## Why This Project Exists & What You Learn

- **Part A (Neural Network Classifier)**: Learn how a task-specific supervised model (`TextVectorization → Embedding → Pooling → Dense`) trains on labeled SMS data, how its word embeddings organize spam vs. ham vocabulary in 2D PCA space, and how to package preprocessing *inside* a `.keras` model for clean inference.
- **Part B (LLM Backends & Gradio UI)**: Learn how to evaluate zero-shot, few-shot, and chain-of-thought prompting on the exact same task using cloud (**Groq**) and local (**Ollama**) LLMs, and expose all backends behind a unified **Gradio** interface to compare accuracy, latency, and reasoning.

## Architecture Diagram

```mermaid
flowchart TD
    User["User / SMS Input"] --> UI["Gradio Web Interface<br/>(scripts/launch_gradio.py)"]

    UI -->|"Backend: Keras NN"| NN["Keras Spam Classifier<br/>(models/spam_classifier_model.keras)"]
    UI -->|"Backend: Groq / Ollama"| Prompt["Prompt Builder<br/>(zero_shot | few_shot | chain_of_thought)"]

    subgraph PartA["Part A: Neural Network Pipeline (scripts/train_spam_nn.py)"]
        Data["UCI SMS Spam Collection<br/>(5,574 messages: 70/15/15 split)"] --> TV["TextVectorization<br/>(max_tokens=10000, len=120)"]
        TV --> Emb["Embedding Layer<br/>(10000 x 64)"]
        Emb --> Pool["GlobalAveragePooling1D -> Dense(32, ReLU) -> Dropout(0.3) -> Sigmoid"]
        Pool --> NN
        Emb --> PCA["2D PCA Embedding Plots<br/>(untrained vs trained)"]
    end

    subgraph PartB["Part B: LLM Inference Backends"]
        Prompt -->|"GROQ_API_KEY"| Groq["Groq API<br/>(llama-3.1-8b-instant, gpt-oss-20b)"]
        Prompt -->|"http://localhost:11434"| Ollama["Local Ollama Server<br/>(gemma3:4b, llama3.1:8b)"]
    end

    NN --> Out["Prediction: Spam / Ham + Probability"]
    Groq --> Out
    Ollama --> Out
```

## Project Structure

```text
mp1-spam-classification/
├── configs/
│   └── spam_classifier.yaml          # Hyperparameters, probe words, Groq/Ollama model list
├── models/
│   └── spam_classifier_model.keras   # Trained self-contained Keras model (raw string input)
├── notebooks/                        # Cleaned reference notebooks (Part A, Part B, Groq/Ollama)
├── scripts/
│   ├── train_spam_nn.py              # Part A: train NN, evaluate, save PCA & loss plots
│   └── launch_gradio.py              # Part B: launch Gradio comparison UI
├── src/mp1_spam/
│   ├── nn_classifier/                # UCI SMS Spam loader, Keras model, PCA/curve plots
│   ├── llm_backends/                 # Zero-shot/Few-shot/CoT prompts, Groq & Ollama clients
│   └── utils.py                      # Config loader & seeding
└── tests/                            # Unit tests for NN classifier & LLM backends
```

## Setup & Usage

```bash
uv sync

# Part A: Train NN & generate training/PCA plots
uv run python scripts/train_spam_nn.py --config configs/spam_classifier.yaml

# Part B: Launch Gradio multi-backend UI
export GROQ_API_KEY="your_groq_key"   # optional for Groq models
uv run python scripts/launch_gradio.py --config configs/spam_classifier.yaml

# Lint & tests
make lint
make test
```

## Observed Local Outputs & How to Read Them

### Part A — Keras Neural Network (`scripts/train_spam_nn.py`, 10 epochs)
- **Test Accuracy**: **98%** (`836` held-out test messages)
  - `Ham` (724): Precision `0.98`, Recall `1.00`, F1 `0.99`
  - `Spam` (112): Precision `0.99`, Recall `0.85`, F1 `0.91`
- **Sample Inference** (`models/spam_classifier_model.keras`):
  - `"WINNER!! As a valued customer you have been selected to receive a £900 prize!"` → **Spam (`0.9251`)**
  - `"Hey, are we still meeting at 5pm for coffee?"` → **Ham (`0.0074`)**
- **How to read this**: Notice the precision/recall tradeoff on `Spam` (`0.99` precision vs. `0.85` recall)—the model almost never flags legitimate messages as spam (high Ham recall `1.00`), while catching 85% of spam. In `artifacts/embeddings_trained_pca.png`, spam-heavy tokens (`free`, `win`, `prize`, `urgent`) separate from everyday words (`meeting`, `hello`, `thanks`).

## Datasets, Sources & Licences

| Dataset | Source & Stable Link | Licence | What Is Used |
|---|---|---|---|
| **SMS Spam Collection** | [UCI Machine Learning Repository #228](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) · DOI: [`10.24432/C5CC84`](https://doi.org/10.24432/C5CC84) · [Direct ZIP](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) | CC BY 4.0 | All 5,574 English SMS messages (`ham`/`spam`), stratified 70% train / 15% validation / 15% test split. |
