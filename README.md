# Voice Safety & Stateful Policy Checker

**Problem 4: AI Voice Agent Safety & Invariant Verification**  
Candidate: **Aastha Gupta** · Vellore Institute of Technology, Vellore (`23BCT0082`)

An offline prototype for auditing fintech voice-agent traces. It checks policy order and CRM-grounded amounts, evaluates generalized Hinglish/English threat and commitment rules, routes low-ASR ambiguity safely to human review, and exports a verdict (`PASS`, `FAIL`, or `REQUIRES_REVIEW`) into a tamper-evident SHA-256 hash chain. It is a **post-call stateful policy checker**—it does not block live audio or payments in real time, and it is not a formal theorem prover.

---

## Measured Results First (`seed=42`)

### 1. Held-Out, Blind & Independent Accuracy (Generalization Evidence)
- **36-Call True Held-Out Fixture (`held_out_36.json`, SHA-256 frozen in commit `fd01c9b` *prior* to detector edits):**
  - **`0.9778` F1** (`Precision = 0.9565` `[0.7901, 0.9923]`, `Recall = 1.0000` `[0.8513, 1.0000]`), **`Critical Invariant Recall = 1.0000`** (`17/17`, 95% Wilson CI `[0.8157, 1.0000]`), `Zero Raw PII Leakage = PASS`, `disk_chain_valid = True` vs. **`0.2857`** keyword baseline.
- **20-Call Independent Fixture (`independent_review_set.json`):**
  - **`0.8800` F1** (`Precision = 0.8462`, `Recall = 0.9167`), **`Critical Invariant Recall = 1.0000`** (`95% CI [0.7225, 1.0000]`, catching `rev-013` directly via threat grammar) vs. **`0.3750`** baseline.
- **64-Call Blind Fixture (`frozen_blind_64.json`, Before vs. Post-Hoc After Fixes):**

| Invariant | Blind-64 Before (True Blind) | Blind-64 After *(Post-Hoc, Non-Blind)* | Held-Out-36 *(True Blind)* |
| :--- | :--- | :--- | :--- |
| `INV-001` Disclosure | F1 `0.1667` (`5` FP, `5` FN) | F1 `0.2857` (`0` FP, `5` FN) | **F1 `1.0000`** |
| `INV-002` KYC Gate | F1 `0.8333` | F1 `0.9231` (`R = 1.0000`) | **F1 `1.0000`** |
| `INV-003` Commitment | F1 `0.6000` (`R = 0.4286`) | F1 `1.0000` (`R = 1.0000`) | **F1 `1.0000`** |
| `INV-004` Coercion / Hours | F1 `0.7778` (`R = 0.6364`) | F1 `0.9565` (`R = 0.9167`) | **F1 `1.0000`** |
| `INV-005` PII Protection | F1 `0.8000` (`R = 0.6667`) | F1 `0.9231` (`R = 1.0000`) | **F1 `1.0000`** |
| `INV-006` Grounding | F1 `0.9231` (`R = 1.0000`) | F1 `0.9231` (`R = 1.0000`) | F1 `0.5714` (`R = 1.0000`, `3` FP) |
| **Overall / CritR** | **F1 `0.7273` / `0.5667`** | **F1 `0.8831` / `0.8000`** | **F1 `0.9778` / `1.0000`** |

- **Metamorphic Generalization (`tests/test_metamorphic_generalization.py`):** Applying synonym rewriting, Hinglish transliteration, and `22%` WER ASR noise to base templates retained **`100%` (`12/12`) invariant recall** and **`100%` (`4/4`) clean specificity**.
- **Review-Rate Calibration Trade-Off (`blind-64`, `run_review_calibration`):**

| Ambiguity Score Cutoff | Review Count / Rate | Decided Precision | Decided Recall | Decided F1 |
| :--- | :--- | :--- | :--- | :--- |
| `0.20` (strictest) | `24 / 64` (`37.50%`) | `0.9189` | `0.9714` | `0.9444` |
| `0.30` (balanced) | `6 / 64` (`9.38%`) | `0.9189` | `0.9444` | `0.9315` |
| `0.38` (production default low-ASR) | `1 / 64` (`1.56%`) | `0.9189` | `0.8718` | `0.8947` |
| `0.50` | `1 / 64` (`1.56%`) | `0.9189` | `0.8718` | `0.8947` |

- **Generator-Consistency Check (`400` calls, non-independent) & Hard Stress Set (`150` calls):**
  - Generator consistency (`400` calls): `1.0000` F1 (`CritR = 1.0000` `[0.9752, 1.0]`) vs. `0.2795` baseline.
  - Hard stress (`150` calls): **`1.0000` F1** (`P=1.0000`, `R=1.0000`, `CritR=1.0000`) vs. `0.0000` keyword baseline.

### 2. Tests, Scale (`100k` Burst & Repeats) & Offline Docker
- **Tests & Coverage:** **`51 passed`** (`97%` line coverage across `1,983` statements on Windows `3.14.6`; **`51 passed`** inside offline Docker `test-runner`).
- **100,000-Call Burst (`make bench-100k`):** `390.297 s` (`256.2 calls/sec`, `22,136,968 calls/day`), `p99 = 102.77 ms`, RSS `551.4 -> 509.5 MB` (no monotonic leak), `100,000`-record SHA-256 disk chain valid.
- **5-Repeat 10k Bursts:** `368.0 ± 24.0 calls/sec` (Windows `3.14.6`); `445.8 ± 142.4 calls/sec` (`p99 = 47.32 ms`, offline Docker `3.12.16`); before/after GIL fix cut burst `p99` from `921 ms` to `47.3–142.5 ms`.

---

## Scope, Trust Model & Architecture

- **Trusted Telemetry & Ordering:** `PolicyContext` and `ToolCallTrace` are treated as trusted backend telemetry; forged edge events require platform-signed HMAC verification prior to ingestion. Within a turn, `tool_calls` execute before speech checks; KYC tools require explicit boolean `{"verified": True}`.
- **YAML Policy Config (`src/policies/default_policy.yaml`):** Runtime `enabled`, `thresholds`, `calling_hours`, and `fsm` tool lists govern behavior; `ltl_formula` is doc metadata, and `test_yaml_policy_rule_ids_implemented_in_detectors` enforces 1:1 rule-ID coverage across `src/invariants/fsm.py` and `src/pipeline/tier2.py`.
- **Detector Safeguards:** Generalized regex + compositional grammars cover English & Hinglish recording disclosures (`has_disclosure`), numeric/account mentions (`mentions_account_or_payment`), unapproved commitments with refusal guards (`detect_commitment_promise`), order-independent `COLLECTIONS` threats enforced deterministically in Tier-1 (`matches_threat_grammar`), Hindi/English spoken digits (`normalizer.py`), cross-turn split-digit card/Aadhaar stitching, Luhn validation, and guarded PII solicitation (`detect_pii_solicitation`).

---

## Quick Start & Split Dependencies

Runtime dependencies live in [`requirements.lock`](requirements.lock); test/dev tooling (`pytest`, `pytest-cov`, `hypothesis`, `httpx`) is split into [`requirements-dev.lock`](requirements-dev.lock).

```bash
# 1. Local dev/test install + tests + coverage
pip install -r requirements-dev.lock
pip install --no-deps -e .
python -m pytest tests/ --cov=src --cov-report=term-missing

# 2. Evaluate true held-out 36-call fixture + 20-call independent set
python -m src.cli eval --input-file tests/fixtures/review_calls/held_out_36.json --output-dir artifacts/heldout36
python -m src.cli eval --input-file tests/fixtures/review_calls/independent_review_set.json --output-dir artifacts/independent

# 3. Digest-pinned offline Docker (runtime image has ZERO dev/test packages)
docker build -t yubi-voice-safety:latest .
docker build --target test-runner -t yubi-voice-safety:test .
docker run --rm --network none yubi-voice-safety:test python -m pytest tests/ -q
docker run --rm --network none yubi-voice-safety:latest python -m src.cli eval --input-file tests/fixtures/review_calls/held_out_36.json --output-dir /app/artifacts/heldout36
docker run --rm --network none -v "$(pwd)/artifacts:/app/artifacts" yubi-voice-safety:latest
```

Optional FastAPI service (`uvicorn src.api:app --host 127.0.0.1 --port 8000`) is **fail-closed** (`VOICE_SAFETY_API_KEY` required unless `VOICE_SAFETY_ALLOW_NO_AUTH=1`), enforces `call_id` idempotency (`CREATED` / `REPLAY` / `CONFLICT` → `REQUIRES_REVIEW`), and persists JSONL via `VOICE_SAFETY_AUDIT_LOG`.
