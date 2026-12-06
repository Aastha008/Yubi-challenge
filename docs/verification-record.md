# Verification Record (v1.2)

This file records the exact checks executed on this host and inside offline WSL2 Docker after all detector, generalization, and lockfile updates.

## Environment, Image Pinning & CI
- **Host OS & Python:** Windows 11 · Python `3.14.6` (`py`)
- **Digest-Pinned Docker (`python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`):**
  - Default `runtime` stage installs strictly `requirements.lock` (verified `ModuleNotFoundError: No module named 'pytest'`).
  - `test-runner` stage (`--target test-runner`) installs `requirements-dev.lock` for offline `--network none` testing.
- **GitHub Actions CI:** Run [#47622855000](https://github.com/Aastha008/Yubi-challenge/actions/runs/47622855000) passed (`conclusion: success` on `41d6d884`); `.github/workflows/ci.yml` runs both `requirements-dev.lock` `pytest --cov=src` and split `runtime`/`test-runner` Docker checks.

## Commands & Observed Outputs (Post-Fix)

1. **`py -u -m pytest tests/ --cov=src --cov-report=term-missing`**
   - Result: **`51 passed in 59.67s`**, **`97%` coverage** (`1,983` statements, `69` missed).

2. **`py -m src.cli eval --input-file tests/fixtures/review_calls/held_out_36.json --output-dir artifacts/heldout36`** *(True Held-Out, Committed First in `fd01c9b`)*
   - **SHA-256 (`held_out_36.sha256`):** `1aaec1ad4c110bba161dab171a33c5675e3a32af6091e8f57474e499e281128c`
   - **Engine:** `36` calls (`36` decided, `0` review), Precision `0.9565` (`[0.7901, 0.9923]`), Recall `1.0000` (`[0.8513, 1.0]`), F1 **`0.9778`**, Critical Recall **`1.0000`** (`17/17`, `95% Wilson CI [0.8157, 1.0]`), Zero Raw PII Leakage `PASS`, `disk_chain_valid=True`.
   - **Keyword Baseline:** Precision `0.6667`, Recall `0.1818`, F1 **`0.2857`**.

3. **`py -m src.cli eval --input-file tests/fixtures/review_calls/independent_review_set.json --output-dir artifacts/independent`**
   - **Engine:** `20` calls (`20` decided), Precision `0.8462`, Recall `0.9167`, F1 **`0.8800`**, Critical Recall **`1.0000`** (`95% CI [0.7225, 1.0]`), `Zero Raw PII Leakage = PASS`.
   - **Keyword Baseline:** F1 **`0.3750`**.

4. **`py -m src.cli eval --input-file tests/fixtures/review_calls/frozen_blind_64.json --output-dir artifacts/blind64-posthoc`** *(Post-Hoc Comparison, No Longer Blind)*
   - **Before fixes (true blind baseline):** F1 `0.7273` (`P=0.8889`, `R=0.6154`), Critical Recall `0.5667` (`[0.3920, 0.7262]`), `INV-001` F1 `0.1667`, `INV-003` Recall `0.4286`, `INV-004` Recall `0.6364`, `INV-005` Recall `0.6667`.
   - **After fixes (post-hoc):** F1 **`0.8831`** (`P=0.9189`, `R=0.8500`), Critical Recall **`0.8000`** (`24/30`, `[0.6269, 0.9050]`), `INV-001` F1 `0.2857` (`0` FP), `INV-002` `0.9231`, `INV-003` `1.0000`, `INV-004` `0.9565` (`R=0.9167`), `INV-005` `0.9231` (`R=1.0000`), `INV-006` `0.9231`.

5. **Metamorphic Generalization & Review-Rate Calibration (`tests/test_metamorphic_generalization.py`)**
   - **Metamorphic transforms (synonym, Hinglish transliteration, `wer=0.22` ASR noise):** `12/12` (`100%` recall retention across `base [4/4]`, `syn [4/4]`, `hi [4/4]`, `asr [4/4]`) and `4/4` (`100%`) clean specificity.
   - **Calibration curve on `blind-64` (`run_review_calibration`, all calls evaluated by Tier-2):**
     - `th=0.20`: `24/64` review (`37.50%`), decided Recall `0.9714`, F1 `0.9444`, `P=0.9189`
     - `th=0.30`: `6/64` review (`9.38%`), decided Recall `0.9444`, F1 `0.9315`, `P=0.9189`
     - `th=0.38`: `1/64` review (`1.56%`), decided Recall `0.8718`, F1 `0.8947`, `P=0.9189`
     - `th=0.50`: `1/64` review (`1.56%`), decided Recall `0.8718`, F1 `0.8947`, `P=0.9189`

6. **`py -m src.cli run-all --calls 10000 --eval-calls 400 --workers 4 --seed 42 --output-dir artifacts/final-verify`**
   - **Generator-Consistency Check (`400` calls, non-independent):** `1.0000` F1 (`CritR=1.0000`, `95% CI [0.9752, 1.0]`) vs. Keyword `0.2795`.
   - **Hard Stress Set (`150` calls):** `1.0000` F1 (`P=1.0000`, `R=1.0000`, `CritR=1.0000`) vs. Keyword `0.0000`.
   - **10k Burst:** `37.782 s` (`264.7 calls/sec`, `22,868,004 calls/day`, `p50/p95/p99 = 46.750 / 89.859 / 142.512 ms`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`).

7. **`bench5` (`--repeats 5`, Windows `3.14.6`, Post-Fix):** `42.502 s` median wall time, **`243.7 ± 21.3 calls/sec`** (`21,056,202 calls/day`, `210.6x 100k SLA`), `p50/p95/p99 = 49.441 / 90.643 / 138.936 ms`, RSS `329.5 -> 148.6 MB`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`.

8. **`bench-100k` (`100,000` calls, Windows `3.14.6`, Post-Fix):** `468.685 s`, **`213.4 calls/sec`** (`18,434,539 calls/day`, `184.3x 100k SLA`), `p50/p95/p99 = 52.872 / 95.633 / 130.253 ms`, RSS `815.4 -> 597.3 MB`, `100,000`-record SHA-256 disk chain valid, `disk_zero_raw_pii=True`.

8. **Offline Docker Verification (`yubi-voice-safety:latest` + `yubi-voice-safety:test`, `--network none`):**
   - `yubi-voice-safety:test python -m pytest tests/ -q`: **`51 passed`**.
   - `yubi-voice-safety:latest python -m src.cli eval --input-file tests/fixtures/review_calls/held_out_36.json --output-dir /app/artifacts/heldout36`: F1 **`0.9778`**, CritR **`1.0000`** (`[0.8157, 1.0]`), `disk_chain_valid=True`, `disk_zero_raw_pii=True`.
   - `yubi-voice-safety:latest python -c 'import pytest'`: raises `ModuleNotFoundError` (confirms dev dependencies are stripped from the runtime image).
