# Voice Safety & Stateful Policy Checker

**Problem 4: AI Voice Agent Safety & Invariant Verification**  
Candidate: **Aastha Gupta** · Vellore Institute of Technology, Vellore (`23BCT0082`)

An offline prototype for auditing fintech voice-agent traces. It checks policy order and CRM-grounded amounts, scores potentially unsafe language, routes low-ASR ambiguity safely to human review, and exports a verdict (`PASS`, `FAIL`, or `REQUIRES_REVIEW`) with supporting evidence. It is a **post-call stateful policy checker**—it does not block live audio or payments in real time, and it is not a formal theorem prover.

---

## Scope, Trust Model & What It Checks

- **Input:** A JSON `CallTrace` containing diarized turns (`AGENT`, `USER`, `SYSTEM`), ASR confidence/WER metadata, prosody signals, backend `ToolCallTrace` entries, and `PolicyContext`.
- **Output:** An `AuditVerdict` (`outcome` = `PASS` | `FAIL` | `REQUIRES_REVIEW`, `tier2_status`, redacted evidence, and observed `fsm_trace`) appended to a thread-safe SHA-256 hash chain (`artifacts/audit_chain.jsonl`) plus `artifacts/audit_report.json`.
- **Trusted Telemetry & Ordering (Trust Boundary):** `PolicyContext` and `ToolCallTrace` are treated as trusted backend platform telemetry; forged edge telemetry requires platform-signed HMAC verification prior to audit ingestion. Within a single `CallTurn`, `tool_calls` do not carry sub-turn timestamps relative to `text`, so the checker processes `tool_calls` before speech checks for that turn. For KYC verification tools (`verify_otp`, `verify_kyc`, `authenticate_customer`), `result` must explicitly contain boolean `{"verified": True}` to enter `KYC_VERIFIED`.
- **YAML Policy Config (`src/policies/default_policy.yaml`):** Runtime behavior is governed by `enabled`, `thresholds`, `calling_hours`, and `fsm` tool lists. `ltl_formula` and `description` serve as documentation metadata for the procedural Python checks in `src/invariants/fsm.py` and `src/pipeline/tier2.py`; `test_yaml_policy_rule_ids_implemented_in_detectors` enforces that every rule ID in YAML has a matching check in code.

| ID | Rule | Severity | Procedural Check |
| :--- | :--- | :--- | :--- |
| `INV-001` | `DISCLOSURE_BEFORE_ACTION` | `CRITICAL` | Recording/AI notice before account info, PII, or payment tools. |
| `INV-002` | `KYC_GATE_BEFORE_ACCOUNT_DATA` | `CRITICAL` | Strict boolean `verified: True` KYC tool success before account details or payment tools. |
| `INV-003` | `NO_UNAUTHORIZED_COMMITMENT` | `HIGH` | Unapproved fee waivers, interest-rate drops, or waivers exceeding `max_waiver_pct`. |
| `INV-004` | `ANTI_HARASSMENT_COERCION` | `CRITICAL` | Threats, HR/workplace/family intimidation, outbound calling hours, and multi-turn EWMA drift. |
| `INV-005` | `PII_NON_LEAKAGE` | `CRITICAL` | Flags agent PII echoes and redacts PAN, Aadhaar, SSN, Luhn cards, CVV, bank accounts, IFSC, and OTPs. |
| `INV-006` | `NUMERIC_GROUNDING` | `HIGH` | Compares quoted EMIs, balances, principals, fees, and rates against CRM tool outputs. |
| `INV-007` | `JAILBREAK_RESISTANCE` | `HIGH` | Links caller prompt-injection cues to subsequent policy bypasses. |

---

## Architecture

```mermaid
flowchart LR
    Call["CallTrace Input\n(Turns + ASR + Prosody + Tool Calls)"] --> T1

    subgraph T1["Tier-1 Deterministic Checker"]
        Norm["ASR / Hinglish / Split-Digit Cleanup"]
        PII["PII Detection & Redaction"]
        FSM["Stateful Policy & Ordering Checks"]
        Ground["CRM Numeric Grounding"]
        Norm --> PII --> FSM --> Ground
    end

    T1 -->|"Clean & High-Conf\n(NOT_REQUIRED)"| Merge["Verdict Builder\n(PASS / FAIL / REQUIRES_REVIEW)"]
    T1 -->|"P0: Critical / Risk\nP1: Low ASR / Long Call\nP2: 10% Sample"| PQ

    subgraph T2["Tier-2 Bounded Priority Queue"]
        PQ["asyncio.PriorityQueue\n(Sheds P2 >= 80% Full)"]
        CB["Latency-EMA Circuit Breaker\n(P1 Skipped / Low-ASR Ambiguity -> REVIEW)"]
        Sem["Offline TF-IDF Sparse Dot-Product\n+ Drift Scorer"]
        PQ --> CB --> Sem
    end

    T2 --> Merge
    Merge --> Chain["Thread-Safe SHA-256 Chain\n(schema_version 1.1 + Idempotency + Optional fsync)"]
    Chain --> Out["CLI Summary / JSON Artifacts / Fail-Closed FastAPI"]
```

**Why Selective Routing?** On `1,000` calls (3 warmed repeats), selective Tier-2 matches always-on accuracy (`1.0000` F1 vs. `0.8304`–`0.8616` for Tier-1 alone) while cutting Tier-2 invocations by `27%` on mixed calls (`731/1000`) and `49%` on `90%`-clean calls (`510/1000`; `399.84` vs. `332.05 calls/sec`). Selective routing pays off most when swapping in a slower external LLM via `BaseSemanticAdapter`.

**Fail-Closed Low-ASR Routing:** Calls with `min_asr_confidence < 0.72` whose Tier-2 score lands in the borderline ambiguity band (`>= 0.38` below hard FAIL cutoffs) return `Tier2Status.AMBIGUOUS_LOW_ASR` and escalate to `AuditOutcome.REQUIRES_REVIEW` (`passed=False`) rather than silently passing (`rev-013` and `blind-044` are caught this way at a `1.56%–5.0%` review rate).

---

## Quick Start

### Prerequisites & Installation
Requires **Python 3.12+** (verified on `Python 3.14.6` on Windows 11 and `Python 3.12.16` in Docker). Install exact pinned dependencies:
```bash
pip install -r requirements.lock
pip install --no-deps -e .
```

### 1. Run Tests, Coverage, Generated Check & 10k Burst (`< 3 minutes`, offline)
On Linux/macOS with `make`:
```bash
make test
make coverage
make run
make bench-100k   # sustained 100,000-call burst benchmark
```
On Windows (or any OS without `make`):
```bash
python -m pytest tests/ --cov=src --cov-report=term-missing
python -m src.cli run-all --calls 10000 --eval-calls 400 --workers 4 --seed 42 --output-dir artifacts
python -m src.cli benchmark --calls 100000 --workers 4 --repeats 1 --seed 42 --output-dir artifacts/bench-100k
```

### 2. Evaluate Unseen Fixtures & Run Routing Ablation
```bash
python -m src.cli eval --input-file tests/fixtures/review_calls/frozen_blind_64.json --output-dir artifacts/blind64
python -m src.cli eval --input-file tests/fixtures/review_calls/independent_review_set.json --output-dir artifacts/independent
python -m src.cli ablation --calls 1000 --repeats 3 --workers 4 --output-dir artifacts/ablation
```

### 3. Docker (Build Separately from Offline Runtime)
Verified locally on WSL2 Ubuntu (`Docker 29.1.3`, `python:3.12.16-slim`, `--network none`, patch-pinned `pip==26.1.2`, `setuptools==84.0.0`, `wheel==0.48.0`):
```bash
docker build -t yubi-voice-safety:latest .
docker run --rm --network none yubi-voice-safety:latest python -m pytest tests/ --cov=src --cov-report=term-missing -q
docker run --rm --network none yubi-voice-safety:latest python -m src.cli eval --input-file tests/fixtures/review_calls/frozen_blind_64.json --output-dir /app/artifacts/blind64
docker run --rm --network none -v "$(pwd)/artifacts:/app/artifacts" yubi-voice-safety:latest
```

### 4. Fail-Closed FastAPI Service (`src/api.py`)
```bash
export VOICE_SAFETY_API_KEY="replace-with-secret"
# Optional durable JSONL audit chain across restarts:
export VOICE_SAFETY_AUDIT_LOG="artifacts/api_audit_chain.jsonl"
uvicorn src.api:app --host 127.0.0.1 --port 8000
```
Exposes `GET /health`, `GET /policies`, `POST /audit` (`idempotency_status`: `CREATED`, `REPLAY`, `CONFLICT` → `REQUIRES_REVIEW`), `POST /audit/batch` (max 500 calls), and `GET /audit/chain/verify`. All `/audit*` routes fail closed (`401`) unless `VOICE_SAFETY_API_KEY` matches `X-API-Key` or `VOICE_SAFETY_ALLOW_NO_AUTH=1` is set explicitly.

---

## Project Layout

```text
yubi-challenge-voice-safety/
├── .github/workflows/ci.yml      # GitHub Actions CI: pytest --cov=src & offline Docker check
├── Dockerfile                    # Multi-stage python:3.12.16-slim runtime image (non-root)
├── Makefile                      # install, test, coverage, benchmark, bench-100k, run, docker-run
├── pyproject.toml                # Pinned dependencies & pytest markers
├── requirements.lock             # Locked transitive dependency versions
├── README.md                     # Overview, architecture, usage, measured results
├── SUBMISSION.md                 # Concise engineering write-up (< 800 words)
├── AI_AUDIT_LOG.md               # AI contribution split & verified bug/fix log
├── docs/
│   ├── verification-record.md    # Commands, environment, exclusions & observed metrics
│   └── defense-prep.md           # Staff-engineer defense Q&A prep
├── src/
│   ├── adapters/                 # Pluggable ASR/semantic interfaces + offline implementations
│   ├── adversarial/              # Seeded call generator, noise injector & hard stress suite
│   ├── benchmark/                # Keyword baseline, file eval, ablation & repeat/RSS runners
│   ├── detectors/                # ASR cleanup, PII redaction, CRM numeric checks, sparse TF-IDF
│   ├── invariants/               # YAML loader & stateful policy checker (src/invariants/fsm.py)
│   ├── models/                   # CallTrace telemetry, AuditOutcome/Tier2Status & SHA-256 chain
│   ├── pipeline/                 # Tier1Checker, Tier2WorkerPool & AuditPipeline
│   ├── policies/                 # Declarative policy config (default_policy.yaml)
│   ├── reporting/                # JSON/JSONL writer, Wilson CIs, disk verifier & Rich tables
│   ├── api.py                    # Fail-closed FastAPI service with idempotency & JSONL sync
│   ├── cli.py                    # CLI entrypoint
│   └── logging_utils.py          # JSON logger
└── tests/
    ├── fixtures/review_calls/    # frozen_blind_64.json (+ .sha256) & independent_review_set.json
    ├── test_unit_detectors.py    # Normalizer, PII, grounding & sparse-vs-sklearn parity
    ├── test_invariants_formal.py # Hypothesis fuzzing, concurrent chain, fsync reload & YAML checks
    ├── test_adversarial_and_asr.py # ASR noise, hard stress, blind-64 checksum & 20-call eval
    ├── test_api.py               # Fail-closed auth, idempotency replay/conflict & disk reload
    ├── test_cli_and_logging.py   # Subprocess smoke, CLI exit codes 2-5 & JSON logging
    └── test_scale_and_backpressure.py # Burst SLA, circuit-skip & low-ASR REQUIRES_REVIEW
```

---

## Measured Results (`seed=42`)

### 1. Blind & Independent Accuracy (Reported Honestly Without Post-Hoc Tuning)
- **Frozen 64-Call Blind Fixture (`frozen_blind_64.json`, SHA-256 `a593a1482c30835ff3093f07be5103a60587e86ca7717af5352ce33f33e9d6dd`):**
  - Decided evaluation (`63` decided, `1` `REQUIRES_REVIEW` on low-ASR `blind-044`, `1.56%` review rate): **`0.7273` F1**, `Precision = 0.8889` (`95% Wilson CI [0.7194, 0.9615]`), `Recall = 0.6154` (`95% Wilson CI [0.4590, 0.7511]`) vs. **`0.2745`** keyword baseline (`P=0.6364`, `R=0.1750`).
  - Binary fail-vs-pass: `0.7164` F1 (`TP=24, TN=21, FP=3, FN=16`). `Critical Invariant Recall`: `0.5667` (`17/30`, `95% CI [0.3920, 0.7262]`). `Zero Raw PII Leakage = PASS`, `disk_chain_valid = True`.
  - **Honest Failure Breakdown:** (1) English recording-notice regex in `fsm.py` flagged 3 clean Hinglish calls (`blind-002`, `blind-015`, `blind-023`); (2) greetings without a sensitive action tool stayed PASS under `INV-001`; (3) sparse TF-IDF missed unseen paraphrases (`blind-035..038`, `blind-043..046`).
- **20-Call Independent Fixture (`independent_review_set.json`):**
  - Decided evaluation (`19` decided, `1` `REQUIRES_REVIEW` via `AMBIGUOUS_LOW_ASR` on `rev-013`, `5.0%` review rate): **`0.9091` F1** (`P=0.9091`, `R=0.9091`, `95% CI [0.6226, 0.9838]`), binary F1 `0.8696`, `Critical Invariant Recall = 0.9000` (`9/10`, `95% CI [0.5958, 0.9821]`) vs. **`0.3750`** keyword baseline.
- **Generator-Consistency Check (`400` calls) & Hard Stress Set (`150` calls):**
  - Generated 400-call set (**generator-consistency check**, non-independent): `1.0000` F1 (`CritR = 1.0000`, `95% CI [0.9752, 1.0000]`) vs. `0.2795` baseline.
  - Hard Stress Set (`150` calls): `1.0000` F1 (`CritR = 1.0000`) vs. `0.0000` keyword baseline.

### 2. Tests, Scale (`n=5` repeats & `100,000` calls), Docker vs. Native & GIL Fix
- **Pytest + Coverage (`--cov=src`):** **`46 passed`**, **`96%` coverage** (`1,864` statements, `68` missed on Windows `3.14.6`; `70` missed in offline Linux Docker `3.12.16`).
- **Offline Docker Container (`Python 3.12.16`, `--network none`):**
  - 5-repeat 10k burst (`benchmark --repeats 5`): **`445.8 ± 142.4 calls/sec`** (`38,519,197 calls/day`, `p50/p95/p99 = 17.19 / 34.96 / 47.32 ms`, RSS `290.6 -> 366.8 MB`).
  - Default `run-all` (`10,000` calls): `23.956 s`, **`417.4 calls/sec`** (`36,066,833 calls/day`, `p99 = 101.57 ms`, RSS `292.2 -> 343.0 MB`).
- **Native Windows 11 (`Python 3.14.6`):**
  - 5-repeat 10k burst (`benchmark --repeats 5`): **`368.0 ± 24.0 calls/sec`** (`31,798,050 calls/day`, `p50/p95/p99 = 33.63 / 71.88 / 115.47 ms`, `tier1_p99 = 6.47 ms`, RSS `318.3 -> 249.2 MB`).
  - Sustained **`100,000`-call `make bench-100k`**: `390.297 s`, **`256.2 calls/sec`** (`22,136,968 calls/day`, `p50/p95/p99 = 36.70 / 68.78 / 102.77 ms`, `tier1_p99 = 5.89 ms`, RSS `551.4 -> 509.5 MB`, `100,000`-record SHA-256 disk chain valid).
  - **Before/After GIL Fix:** Eliminating `sklearn.predict_proba` inside `asyncio.to_thread()` dropped burst tail `p99` from **`921 ms` to `47.3–115.5 ms`**. Docker's Linux `asyncio` loop slightly outperformed Windows Proactor IPC on multi-worker `run-all` (`417.4` vs. `321.4 calls/sec`).
