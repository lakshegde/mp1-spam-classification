.PHONY: setup lint test train app

setup:
	uv sync

lint:
	uv run ruff check src scripts tests

test:
	uv run pytest -v

train:
	uv run python scripts/train_spam_nn.py --config configs/spam_classifier.yaml

app:
	uv run python scripts/launch_gradio.py --config configs/spam_classifier.yaml
