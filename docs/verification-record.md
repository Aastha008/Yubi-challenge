# Verification Record (v1.1)

This file records the exact checks executed on this host and inside offline WSL2 Docker after all corrections.

## Environment & Tooling
- **Host OS & Python:** Windows 11 · Python `3.14.6` (`py`)
- **Docker (WSL2 Ubuntu, Docker `29.1.3`):** Verified locally with `yubi-voice-safety:latest` (`python:3.12.16-slim`, `--network none`, patch-pinned `pip==26.1.2`, `setuptools==84.0.0`, `wheel==0.48.0`, plus locked `requirements.lock`).
- **CI Workflow:** `.github/workflows/ci.yml` runs `pytest --cov=src` and offline `docker build` + `--network none` verification on push/PR.

## Commands & Observed Outputs

1. **`py -m pytest tests/ --cov=src --cov-report=term-missing`**
   - Result: **`46 passed in 78.91s`**, **`96%` coverage** (`1,864` statements, `68` missed on Windows; `1,864` statements, `70` missed = `96%` inside Docker Linux).

2. **`py -m src.cli eval --input-file tests/fixtures/review_calls/frozen_blind_64.json --output-dir artifacts/blind64`**
   - **SHA-256 Freeze (`frozen_blind_64.sha256`):** `a593a1482c30835ff3093f07be5103a60587e86ca7717af5352ce33f33e9d6dd` (frozen before detector evaluation; zero detector edits afterwards).
   - **Engine:** `64` calls (`63` decided, `1` `REQUIRES_REVIEW` via `AMBIGUOUS_LOW_ASR` on `blind-044`, `1.56%` review rate), Decided Precision `0.8889` (`95% Wilson CI [0.7194, 0.9615]`), Recall `0.6154` (`CI [0.4590, 0.7511]`), Decided F1 **`0.7273`**, Binary F1 `0.7164` (`TP=24, TN=21, FP=3, FN=16`), Critical Recall **`0.5667`** (`17/30`, `CI [0.3920, 0.7262]`), Zero Raw PII Leakage `PASS`, `disk_chain_valid=True` (`64` records).
   - **Keyword Baseline:** Precision `0.6364`, Recall `0.1750`, F1 **`0.2745`**.

3. **`py -m src.cli eval --input-file tests/fixtures/review_calls/independent_review_set.json --output-dir artifacts/independent`**
   - **Engine:** `20` calls (`19` decided, `1` `REQUIRES_REVIEW` via `AMBIGUOUS_LOW_ASR` on `rev-013`, `5.0%` review rate), Decided Precision `0.9091`, Recall `0.9091`, F1 **`0.9091`** (`95% CI [0.6226, 0.9838]`), Binary F1 `0.8696`, Critical Recall **`0.9000`** (`9/10`, `95% CI [0.5958, 0.9821]`), Zero Raw PII Leakage `PASS`, `disk_chain_valid=True`.
   - **Keyword Baseline:** Precision `0.7500`, Recall `0.2500`, F1 **`0.3750`**.

4. **`py -m src.cli ablation --calls 1000 --repeats 3 --workers 4 --output-dir artifacts/ablation`**
   - **Mixed Corpus (`1,000` calls):** `tier1_only` `392.01 cps` (`F1=0.8616`, `CritR=0.8367`); `tier1_selective_tier2` `408.44 cps` (`731` Tier-2 calls, `F1=1.0`, `CritR=1.0`); `tier1_always_on_tier2` `413.05 cps` (`1,000` Tier-2 calls, `F1=1.0`).
   - **90%-Clean Corpus (`1,000` calls):** `tier1_only` `464.40 cps` (`F1=0.8304`, `CritR=0.7846`); `tier1_selective_tier2` `399.84 cps` (`510` Tier-2 calls, `F1=1.0`); `tier1_always_on_tier2` `332.05 cps` (`1,000` Tier-2 calls, `F1=1.0`).
   - **Controlled Overload Probe (`60` calls, `8`-slot queue):** `enqueued=50`, `shed_p2=1`, `skipped_circuit=8`, `backpressure_waits=42`, `circuit_trips=1`, `outcome_breakdown={"PASS": 28, "FAIL": 24, "REQUIRES_REVIEW": 8}`.

5. **`py -m src.cli benchmark --calls 10000 --workers 4 --repeats 5 --seed 42 --output-dir artifacts/bench5`**
   - **Native Windows (`3.14.6`):** **`368.0 ± 24.0 calls/sec`** (`31,798,050 calls/day`, `318.0x 100k SLA`), `p50/p95/p99 = 33.627 / 71.883 / 115.475 ms`, `tier1_p99 = 6.465 ms`, RSS `318.3 -> 249.2 MB`, `disk_chain_valid=True`.

6. **`py -m src.cli benchmark --calls 100000 --workers 4 --repeats 1 --seed 42 --output-dir artifacts/bench-100k`**
   - **Native Windows (`3.14.6`):** `390.297 s`, **`256.2 calls/sec`** (`22,136,968 calls/day`, `221.4x 100k SLA`), `p50/p95/p99 = 36.700 / 68.782 / 102.765 ms`, `tier1_p99 = 5.887 ms`, RSS `551.4 -> 509.5 MB`, `disk_chain_records = 100000`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`.

7. **`py -m src.cli run-all --calls 10000 --eval-calls 400 --workers 4 --seed 42 --output-dir artifacts/final-verify`**
   - **Generated Consistency Check (`400` calls, non-independent):** `1.0000` F1 (`CritR=1.0000`, `95% CI [0.9752, 1.0]`) vs. Keyword `0.2795`.
   - **Hard Stress Set (`150` calls):** `1.0000` F1 (`CritR=1.0000`) vs. Keyword `0.0000`.
   - **10k Burst:** `31.114 s`, `321.4 calls/sec`, `p50/p95/p99 = 39.450 / 76.844 / 103.705 ms`.

8. **Offline Docker Verification (WSL2 `Ubuntu`, Docker `29.1.3`, `Python 3.12.16`, `--network none`):**
   - `docker build -t yubi-voice-safety:latest .` succeeded cleanly.
   - `docker run --rm --network none yubi-voice-safety:latest python -m pytest tests/ --cov=src --cov-report=term-missing -q`: **`46 passed`**, **`96%` coverage**.
   - `docker run --rm --network none yubi-voice-safety:latest python -m src.cli eval --input-file tests/fixtures/review_calls/frozen_blind_64.json --output-dir /app/artifacts/blind64`: **`0.7273` F1**, `CritR=0.5667`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`.
   - `docker run --rm --network none yubi-voice-safety:latest python -m src.cli benchmark --calls 10000 --workers 4 --repeats 5 --seed 42 --output-dir /app/artifacts/bench5`: **`445.8 ± 142.4 calls/sec`** (`38,519,197 calls/day`, `p50/p95/p99 = 17.188 / 34.959 / 47.317 ms`, RSS `290.6 -> 366.8 MB`).
   - `docker run --rm --network none yubi-voice-safety:latest`: `23.956 s` burst (`417.4 calls/sec`, `p50/p95/p99 = 27.150 / 63.911 / 101.572 ms`, RSS `292.2 -> 343.0 MB`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`).
