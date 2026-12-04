PYTHON ?= python3
IMAGE_NAME ?= yubi-voice-safety:latest
SEED ?= 42
EVAL_CALLS ?= 400
BENCH_CALLS ?= 10000
OUTPUT_DIR ?= artifacts

.PHONY: help install test benchmark run docker-build docker-run clean

help:
	@echo "Yubi AI Voice Agent Safety & Invariant Verification Engine"
	@echo "Targets:"
	@echo "  make run         - Run full verification: pytest + adversarial eval + 100k/day scale benchmark (<3 min)"
	@echo "  make test        - Run unit, adversarial, and formal invariant test suite"
	@echo "  make benchmark   - Run high-throughput 100,000+ calls/day burst benchmark"
	@echo "  make docker-run  - Build reproducible multi-stage image and execute offline pipeline"
	@echo "  make clean       - Remove generated artifacts and caches"

install:
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install --no-deps -e .

test:
	$(PYTHON) -m pytest tests/ -v

benchmark:
	$(PYTHON) -m src.cli benchmark --calls $(BENCH_CALLS) --seed $(SEED) --output-dir $(OUTPUT_DIR)

run:
	$(PYTHON) -m pytest tests/ -q
	$(PYTHON) -m src.cli run-all --calls $(BENCH_CALLS) --eval-calls $(EVAL_CALLS) --seed $(SEED) --output-dir $(OUTPUT_DIR)

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm --network none -v "$(CURDIR)/$(OUTPUT_DIR):/app/artifacts" $(IMAGE_NAME)

clean:
	rm -rf $(OUTPUT_DIR) .pytest_cache .hypothesis htmlcov
	find . -type d -name "__pycache__" -exec rm -rf {} +
