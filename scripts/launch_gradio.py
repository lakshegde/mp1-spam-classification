"""Launch the Gradio UI comparing Keras NN, PyTorch NN, Groq API, and Ollama."""

import argparse
from pathlib import Path

import gradio as gr

from mp1_spam.llm_backends import classify_with_groq, classify_with_ollama
from mp1_spam.nn_classifier import load_saved_classifier, predict_spam_nn
from mp1_spam.pytorch_classifier import load_pytorch_checkpoint, predict_spam_pytorch
from mp1_spam.utils import load_yaml_config


def build_gradio_app(cfg: dict) -> gr.Blocks:
    """Create the Gradio interface for multi-backend spam classification."""
    model_path = Path(cfg.get("model_path", "models/spam_classifier_model.keras"))
    nn_model = load_saved_classifier(model_path) if model_path.exists() else None

    pt_path = Path(cfg.get("pytorch_model_path", "models/spam_classifier_pytorch.pt"))
    pt_bundle = load_pytorch_checkpoint(pt_path) if pt_path.exists() else None

    llm_cfg = cfg.get("llm", {})
    groq_models = list(llm_cfg.get("groq_models", ["llama-3.1-8b-instant"]))
    ollama_models = list(llm_cfg.get("ollama_models", ["gemma3:4b"]))
    ollama_url = str(llm_cfg.get("ollama_base_url", "http://localhost:11434"))

    backend_choices = (
        ["Keras Neural Network", "PyTorch Neural Network"]
        + [f"Groq: {m}" for m in groq_models]
        + [f"Ollama: {m}" for m in ollama_models]
    )

    def classify(sms_text: str, backend: str, strategy: str) -> str:
        if not sms_text.strip():
            return "Please enter an SMS message."
        if backend == "Keras Neural Network":
            if nn_model is None:
                return f"Trained model not found at {model_path}. Run scripts/train_spam_nn.py."
            label, prob = predict_spam_nn(nn_model, sms_text)
            return f"Prediction: {label} (spam probability = {prob:.4f})"
        if backend == "PyTorch Neural Network":
            if pt_bundle is None:
                return f"PyTorch model not found at {pt_path}. Run scripts/train_spam_pytorch.py."
            pt_model, pt_vocab = pt_bundle
            label, prob = predict_spam_pytorch(pt_model, pt_vocab, sms_text)
            return f"Prediction: {label} (spam probability = {prob:.4f})"
        if backend.startswith("Groq: "):
            model_name = backend.removeprefix("Groq: ")
            return classify_with_groq(sms_text, model=model_name, strategy=strategy)  # type: ignore[arg-type]
        if backend.startswith("Ollama: "):
            model_name = backend.removeprefix("Ollama: ")
            return classify_with_ollama(
                sms_text,
                model=model_name,
                strategy=strategy,  # type: ignore[arg-type]
                base_url=ollama_url,
            )
        return f"Unknown backend: {backend}"

    with gr.Blocks(title="SMS Spam Classification — NN vs. LLMs") as demo:
        gr.Markdown(
            "# SMS Spam Classification\n"
            "Compare Keras & PyTorch Neural Networks with Groq and Ollama LLMs."
        )
        with gr.Row():
            sms_input = gr.Textbox(
                label="SMS Message",
                placeholder="Enter an SMS message to classify...",
                lines=3,
            )
        with gr.Row():
            backend_dd = gr.Dropdown(
                choices=backend_choices,
                value=backend_choices[0],
                label="Model Backend",
            )
            strategy_dd = gr.Dropdown(
                choices=["zero_shot", "few_shot", "chain_of_thought"],
                value="zero_shot",
                label="LLM Prompting Strategy",
            )
        submit_btn = gr.Button("Classify", variant="primary")
        output_box = gr.Textbox(label="Classification Output", lines=5)

        gr.Examples(
            examples=[
                ["WINNER!! As a valued customer you have been selected to receive a £900 prize!"],
                ["Hey, are we still meeting at 5pm for coffee?"],
            ],
            inputs=sms_input,
        )
        submit_btn.click(
            fn=classify, inputs=[sms_input, backend_dd, strategy_dd], outputs=output_box
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Gradio Spam Classification UI.")
    parser.add_argument("--config", type=Path, default=Path("configs/spam_classifier.yaml"))
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    app = build_gradio_app(cfg)
    app.launch(share=args.share)


if __name__ == "__main__":
    main()
