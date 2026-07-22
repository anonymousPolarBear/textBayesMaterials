.PHONY: test lint format experiment clean setup-data

# --- Core ---
test:
	pytest

lint:
	ruff check .

format:
	ruff format .

# --- Setup ---
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache

setup-data:
	@if [ -z "$(DATASET_REPO)" ]; then echo "Usage: make setup-data DATASET_REPO=dataset-something"; exit 1; fi
	ln -sf ../$(DATASET_REPO)/data data
	@echo "Symlinked data/ → ../$(DATASET_REPO)/data"
