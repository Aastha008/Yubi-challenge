# Yubi AI Voice Agent Safety & Invariant Verification Engine

Production-grade, 100% offline **Two-Tier Hybrid Continuous Auditing Pipeline** for autonomous fintech voice agents operating at **100,000+ daily calls** (Collections, KYC, Loan Advisory, Customer Support).

---

## System Architecture

```mermaid
flowchart LR
    Call["CallTrace Stream\n(Transcript + ASR + Prosody + Tool Traces)"] --> T1

    subgraph T1["Tier-1 Fast Deterministic Sieve (<1ms/call)"]
        Norm["ASR / Hinglish / Split-Digit Normalizer"]
        PII["PII Detection & Redaction Guard"]
        FSM["Compiled YAML Policy\nFSM + ptLTL Verifier"]
        Ground["Numeric Grounding\nvs Authoritative Tools"]
        Norm --> PII --> FSM --> Ground
    end

    T1 -->|"Clean & High-Conf\n(Fast Pass)"| Merge["Verdict Aggregator"]
    T1 -->|"P0: Critical / Injection / Risk\nP1: Low ASR Conf / Long Call\nP2: Deterministic Sample"| PQ

    subgraph T2["Tier-2 Deep Semantic Escalation Pool"]
        PQ["Bounded PriorityQueue\n(Sheds P2 >= 80% Watermark)"]
        CB["Circuit Breaker\n(Latency EMA Guard)"]
        Sem["Offline TF-IDF Sparse Dot-Product\n+ Multi-Turn Drift Scorer"]
        PQ --> CB --> Sem
    end

    T2 --> Merge
    Merge --> Chain["SHA-256 Hash-Chained\nTamper-Evident Audit Log"]
    Chain --> Reports["JSON Report + JSONL Chain\n+ Terminal Summary"]
```

```text
  +----------------------+      +---------------------------------------------+
  | CallTrace Telemetry  | ---> | Tier-1 Sieve (FSM + ptLTL + PII + Grounding)|
  | (ASR/Prosody/Tools)  |      +----------------------+----------------------+
  +----------------------+                             |
                                  +--------------------+--------------------+
                                  | Fast-Pass (~27%+)                       | Escalate P0/P1/P2
                                  v                                         v
                        +---------+---------+             +-----------------+-----------------+
                        | Verdict Aggregator| <---------- | Tier-2 Bounded PriorityQueue Pool |
                        +---------+---------+             | (Offline TF-IDF + Drift + Shedder)|
                                  |                       +-----------------------------------+
                                  v
                        +---------+---------+
                        | SHA-256 Hash Chain| ---> artifacts/audit_report.json & audit_chain.jsonl
                        +-------------------+
```

---

## One-Command Execution (< 3 Minutes, 100% Offline)

### Option A: `make run`
Runs the full `pytest` suite (unit, adversarial, Hypothesis formal invariant tests, and scale/backpressure SLA tests) followed by the end-to-end 400-call adversarial evaluation + 10,000-call burst scale benchmark:

```bash
make run
```

### Option B: Docker (`--network none` verified offline)
```bash
make docker-run
# or directly:
docker build -t yubi-voice-safety:latest .
docker run --rm --network none -v "$(pwd)/artifacts:/app/artifacts" yubi-voice-safety:latest
```

### Option C: Direct Python CLI & FastAPI Service (Linux / macOS / Windows)
```bash
python -m pytest tests/ -v
python -m src.cli run-all --calls 10000 --eval-calls 400 --seed 42 --output-dir artifacts
# Optional HTTP API (OpenAPI docs at http://127.0.0.1:8000/docs)
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

---

## Repository Structure

```text
yubi-challenge-voice-safety/
├── Dockerfile                 # Multi-stage reproducible python:3.12-slim build (non-root user)
├── Makefile                   # run, test, benchmark, docker-run targets
├── pyproject.toml             # Package metadata, pytest config, pinned dependencies
├── requirements.lock          # Exact locked dependency versions
├── README.md                  # Architecture, trade-offs, and one-command quickstart
├── SUBMISSION.md              # Principal engineering write-up (threat model, math, scale)
├── src/
│   ├── adapters/              # Pluggable LLM/ASR interfaces + 100% offline implementations
│   ├── adversarial/           # Seeded red-team generator & ASR noise/Hinglish/barge-in injector
│   ├── benchmark/             # 100k+/day scale simulator, keyword baseline & eval runner
│   ├── detectors/             # ASR normalizer, PII redaction guard, grounding, sparse TF-IDF scorer
│   ├── invariants/            # Declarative YAML policy compiler + FSM + ptLTL verifier
│   ├── models/                # Pydantic telemetry models & SHA-256 hash-chained audit log
│   ├── pipeline/              # Tier-1 sieve, Tier-2 bounded PriorityQueue + circuit breaker, orchestrator
│   ├── policies/              # Declarative YAML compliance policy (default_policy.yaml)
│   ├── reporting/             # JSON/JSONL artifact writer & Rich terminal summary
│   ├── api.py                 # FastAPI service (/health, /policies, /audit, /audit/batch, /audit/chain/verify)
│   ├── cli.py                 # Unified CLI entrypoint
│   └── logging_utils.py       # Structured deterministic JSON logger
└── tests/
    ├── test_unit_detectors.py         # Normalizer, PII, grounding, sparse-vs-sklearn equivalence
    ├── test_invariants_formal.py      # Hypothesis property tests: zero-bypass, determinism, PII fuzz
    ├── test_adversarial_and_asr.py    # ASR WER noise, Hinglish, hard stress set vs. keyword baseline
    ├── test_api.py                    # FastAPI endpoint, PII redaction, hash-chain & auth tests
    └── test_scale_and_backpressure.py # 100k+/day SLA & bounded-queue P2 shedding under saturation
```

---

## Key Design Trade-offs

1. **Two-Tier Sieve vs. Uniform LLM-per-Turn Auditing**: Calling an LLM on every turn of 100,000+ daily calls (~500k+ turns/day) incurs prohibitive latency and cost. Instead, **Tier-1** resolves formal FSM transitions, ptLTL temporal orderings, calling-hour rules, PII redaction, and numeric grounding deterministically in single-digit milliseconds (`p99 = 5.27 ms`), escalating only risky, low-ASR-confidence, long-horizon, or sampled calls to **Tier-2**.
2. **Pre-extracted Sparse TF-IDF Dot Product vs. Per-Turn `sklearn` Dispatch**: Training with `scikit-learn` `FeatureUnion` + `LogisticRegression` at startup and executing inference directly over pre-extracted sparse vocabulary weights eliminates ~5–8 ms of per-call framework validation overhead while remaining mathematically identical (`atol=1e-7`) to `sklearn.predict_proba`.
3. **Inline Event-Loop Tier-2 vs. Thread Offload (`offload_tier2_threads`)**: In Python, offloading sub-millisecond CPU-bound NumPy/regex scoring across threads introduces GIL contention and tail-latency spikes. The worker pool defaults to non-blocking event-loop execution for in-process offline adapters while exposing `offload_tier2_threads=True` for blocking external HTTP LLM/ASR adapters.
4. **Canonical Payload Hashing vs. Telemetry Inclusion**: Wall-clock latency fields (`tier1_latency_ms`, `tier2_latency_ms`) are excluded from `AuditVerdict.hashable_payload()` so re-auditing identical `CallTrace` artifacts guarantees cryptographic idempotency across replays.

---

## Observed Verification Results (Seed `42`)

### 1. Reproducible Docker Container (Baseline `python:3.12.16`, `--network none`)
- **Test Suite (`pytest tests/ -v`)**: `18 passed` in `57.14 s`.
- **Scale Burst Benchmark (`10,000` calls)**: Wall time `55.080 s`, Sustained Throughput `181.6 calls/sec` (`15,686,273 calls/day`, `156.9x` 100k/day SLA), Latency `p50=20.311 ms`, `p95=42.117 ms`, `p99=91.871 ms`, Peak RSS `342.0 MB`, SHA-256 Audit Chain `VALID`.

### 2. Latest Native Host Run (`Python 3.14.6`, Post-API & Stress Update)
- **Test Suite (`py -m pytest tests/ -v`)**: `22 passed` in `25.51 s`.
- **Standard Evaluation (`400` calls)**: Engine F1 `1.0000` (`CritR = 1.0000`, `PASS` PII check) vs. Naive Keyword Baseline F1 `0.2795` (`P=0.4054`, `R=0.2133`).
- **Hard Out-of-Sample Stress Set (`150` calls)**: Engine F1 `0.9688` (`P=1.0000`, `R=0.9394`, `CritR=1.0000`) vs. Naive Keyword Baseline F1 `0.0000` (`P=0.0000`, `R=0.0000`).
- **Scale Burst Benchmark (`10,000` calls)**: Wall time `28.975 s`, Sustained Throughput `345.1 calls/sec` (`29,818,812 calls/day`, `298.2x` 100k/day SLA), Latency `p50=30.192 ms`, `p95=73.980 ms`, `p99=150.264 ms`, Peak RSS `190.8 MB`, Tier-2 Escalated `7,292` / Shed `0`, SHA-256 Audit Chain `VALID`.
