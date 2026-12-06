PYTHON ?= python3
IMAGE_NAME ?= yubi-voice-safety:latest
SEED ?= 42
EVAL_CALLS ?= 400
BENCH_CALLS ?= 10000
WORKERS ?= 4
OUTPUT_DIR ?= artifacts

.PHONY: help install test benchmark eval-independent ablation run docker-build docker-run clean

help:
	@echo "Yubi AI Voice Agent Safety & Stateful Policy Checker"
	@echo "Targets:"
	@echo "  make install          - Install pinned dependencies from requirements.lock"
	@echo "  make test             - Run pytest unit, property, adversarial, API, and scale tests"
	@echo "  make eval-independent - Evaluate the 20-call independent review fixture"
	@echo "  make ablation         - Compare Tier-1 only vs selective Tier-2 vs always-on Tier-2"
	@echo "  make run              - Run pytest + generated eval + 10k-call burst (<3 min)"
	@echo "  make docker-run       - Build image and run both pytest and CLI offline (--network none)"
	@echo "  make clean            - Remove generated artifacts and caches"

install:
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install --no-deps -e .

test:
	$(PYTHON) -m pytest tests/ -v

eval-independent:
	$(PYTHON) -m src.cli eval --input-file tests/fixtures/review_calls/independent_review_set.json --output-dir $(OUTPUT_DIR)/independent

ablation:
	$(PYTHON) -m src.cli ablation --calls 1000 --repeats 3 --workers $(WORKERS) --output-dir $(OUTPUT_DIR)/ablation

benchmark:
	$(PYTHON) -m src.cli benchmark --calls $(BENCH_CALLS) --workers $(WORKERS) --seed $(SEED) --output-dir $(OUTPUT_DIR)

run:
	$(PYTHON) -m pytest tests/ -q
	$(PYTHON) -m src.cli run-all --calls $(BENCH_CALLS) --eval-calls $(EVAL_CALLS) --workers $(WORKERS) --seed $(SEED) --output-dir $(OUTPUT_DIR)

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm --network none $(IMAGE_NAME) python -m pytest tests/ -q
	docker run --rm --network none -v "$(CURDIR)/$(OUTPUT_DIR):/app/artifacts" $(IMAGE_NAME)

clean:
	rm -rf $(OUTPUT_DIR) .pytest_cache .hypothesis htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} +
