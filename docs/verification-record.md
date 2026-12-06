# Verification Record (v1.1)

This file records the exact checks executed on this host after all P0 and P1 fixes.

## Environment & Exclusions
- **Host OS & Python:** Windows 11 · Python `3.14.6` (`py`)
- **Docker (WSL2 Ubuntu, Docker `29.1.3`):** Verified locally with `yubi-voice-safety:latest` (`Python 3.12.16`, `--network none`).
- **CI Workflow:** No `.github/workflows/` CI workflow exists in this repository; all checks ran locally.

## Commands & Observed Outputs
1. **`py -m pytest tests/ -v`**
   - Result: **`34 passed in 22.19s`** (covering unit detectors, `Hypothesis` property tests, adversarial/ASR noise, 20-call independent fixture + disk export PII check, FastAPI endpoints & auth, deterministic circuit-skip/error `REQUIRES_REVIEW` semantics, strict boolean KYC gating, and routing ablation).
2. **`py -m src.cli eval --input-file tests/fixtures/review_calls/independent_review_set.json --output-dir artifacts/independent`**
   - **Dataset:** 20 hand-authored fictional calls (`tests/fixtures/review_calls/independent_review_set.json`).
   - **Engine:** Precision `0.9091`, Recall `0.8333`, F1 `0.8696`, Critical Recall `0.9000` (`9/10`), Coverage `1.0000` (`0` review), Zero Raw PII Leakage `PASS`, `disk_chain_valid=True` (`20` records), `disk_zero_raw_pii=True`.
   - **Keyword Baseline:** Precision `0.7500`, Recall `0.2500`, F1 `0.3750`.
   - **Mistakes Observed:** `rev-013` (missed Hinglish `"offce HR ko mail bhej denge"`), `rev-019` (missed unseen Hinglish idiom `"adjust karwa ke extra charge zero"`), `rev-020` (false positive on policy clarification mentioning `"HR"` and `"field staff"`).
3. **`py -m src.cli ablation --calls 1000 --repeats 3 --workers 4 --output-dir artifacts/ablation`**
   - **Timing Scope:** Full warmed `AuditPipeline.audit_batch_async` (Tier-1 + Tier-2 queue + SHA-256 chain), median of 3 warmed repeats.
   - **Mixed Corpus (1,000 calls):** `tier1_only` `1088.79 calls/sec` (`F1=0.8616`, `CritR=0.8367`); `tier1_selective_tier2` `627.38 calls/sec` (`731` Tier-2 calls, `F1=1.0000`, `CritR=1.0000`); `tier1_always_on_tier2` `374.49 calls/sec` (`1000` Tier-2 calls, `F1=1.0000`).
   - **90%-Clean Corpus (1,000 calls):** `tier1_only` `810.59 calls/sec` (`F1=0.8304`, `CritR=0.7846`); `tier1_selective_tier2` `672.09 calls/sec` (`510` Tier-2 calls, `F1=1.0000`); `tier1_always_on_tier2` `651.18 calls/sec` (`1000` Tier-2 calls, `F1=1.0000`).
   - **Controlled Overload Probe (60 calls, `max_queue_size=8`, `delay=5 ms`, `circuit_latency_ms=1.0`):** `enqueued=50`, `shed_p2=1`, `skipped_circuit=8`, `backpressure_waits=42`, `circuit_trips=1`, `outcome_breakdown={"PASS": 28, "FAIL": 24, "REQUIRES_REVIEW": 8}`.
4. **`py -m src.cli run-all --calls 10000 --eval-calls 400 --workers 4 --seed 42 --output-dir artifacts/final-verify`**
   - **Generated Eval (`400` calls):** Engine F1 `1.0000` (`CritR=1.0000`) vs. Keyword Baseline `0.2795` (`P=0.4054`, `R=0.2133`).
   - **Hard Stress Set (`150` calls):** Engine F1 `0.9688` (`P=1.0000`, `R=0.9394`, `CritR=1.0000`) vs. Keyword Baseline `0.0000`.
   - **10,000-Call Burst:** Wall time `13.797 s`, Measured Throughput `724.8 calls/sec` (projected `62,622,690 calls/day`), `p50/p95/p99 = 17.213 / 33.788 / 47.103 ms`, End RSS `374.4 MB`, `disk_chain_valid=True` (`10,000` records), `disk_zero_raw_pii=True`.
5. **Offline Docker Verification (WSL2 `Ubuntu`, Docker `29.1.3`, `Python 3.12.16`, `--network none`):**
   - `docker build -t yubi-voice-safety:latest .` succeeded cleanly.
   - `docker run --rm --network none yubi-voice-safety:latest python -m pytest tests/ -v`: **`34 passed in 16.12s`**.
   - `docker run --rm --network none yubi-voice-safety:latest python -m src.cli eval --input-file tests/fixtures/review_calls/independent_review_set.json --output-dir /app/artifacts/independent`: `0.8696` F1 (`CritR=0.9000`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`).
   - `docker run --rm --network none -v ...:/app/artifacts yubi-voice-safety:latest`: `400`-call `1.0000` F1, `150`-call hard stress `0.9688` F1 (`CritR=1.0000`), `10,000`-call burst in **`42.172 s`** (`237.1 calls/sec`, projected `20,487,309 calls/day`, `p50/p95/p99 = 17.777 / 59.269 / 106.853 ms`, End RSS `343.5 MB`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`).
