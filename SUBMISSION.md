**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Aastha Gupta  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0082  
**GitHub Repository Link:** https://github.com/Aastha008/Yubi-challenge  
**Target Commit Hash:** 628bfce6a6f914a01a46d7edc8b7065bc8e9262e

## 1. Problem Definition
Voice agents handling collections, KYC, loan advisory, and support exceed 100,000 calls daily (~500k turns). Telephony transcripts bring ASR noise, barge-ins, Hinglish code-switching, and CRM/OTP calls. Per-turn LLM judges fail latency and cost limits, while keyword rules miss out-of-order disclosures, split-digit PII, fabricated loan amounts, prompt injections, and slow coercive drift.

## 2. Solution Approach with usecase
To audit collections and KYC calls offline, I built a two-tier pipeline:
1. Rules from `default_policy.yaml` compile into typed ASTs (`compiler.py`).
2. Each `CallTrace` enters a Tier-1 sieve that normalizes ASR/Hinglish text, redacts PII, verifies quoted amounts against CRM outputs, and tracks FSM/past-time LTL state.
3. Clean calls fast-pass; risky (`P0`), low-ASR/long (`P1`), and 10% sampled (`P2`) calls enter a bounded `asyncio.PriorityQueue` for Tier-2 semantic and drift scoring.
4. Verdicts chain via SHA-256 (`audit_chain.jsonl`), write `audit_report.json`, and fail CI (exit codes 2–5) on critical misses, PII leaks, broken chains, or `<100k/day` throughput.

I skipped per-turn LLM calls for deterministic Tier-1 checks plus selective Tier-2 scoring, keeping `BaseSemanticAdapter`/`BaseASRAdapter` (`adapters/base.py`) pluggable.

## 3. User Interface Design wherever applicable
The CLI (`cli.py`: `eval`, `benchmark`, `run-all`, wrapped by `make run` and `make docker-run`) prints `Rich` tables covering precision, recall, F1, critical recall, PII status, latency percentiles, memory, and hash-chain validity, plus JSON/JSONL artifacts in `artifacts/`.

## 4. System Architecture & Technical Approach
- **State & Logic:** Calls move through a 6-state FSM (`INIT` → `DISCLOSED` → `KYC_VERIFIED` → `ADVISORY_ACTIVE` → `PAYMENT_AUTHORIZED` → `TERMINATED`) enforcing seven `ptLTL` invariants: `INV-001` disclosure-before-action, `INV-002` KYC gate, `INV-003` waiver limits, `INV-004` calling hours, anti-coercion, and peak-EWMA drift, `INV-005` PII non-leakage, `INV-006` numeric grounding ($\max(10.0, 1.5\%)$ currency; $\max(0.25, 2\%)$ rate), and `INV-007` jailbreak resistance.
- **Implementation:** `normalizer.py` collapses spoken digit/PAN runs, maps homophones and Hinglish terms, and uses `RapidFuzz` consonant skeletons. `pii.py` runs regex and Luhn checks without flagging valid currency values. `semantic.py` trains `FeatureUnion` (`word` 1–3, `char_wb` 3–5 TF-IDF) with `LogisticRegression` at startup, then scores turns via sparse NumPy dot-products and denial-aware regex cues. `tier2.py` runs the `asyncio.PriorityQueue` and latency-EMA circuit breaker; `audit.py` hashes `SHA-256(seq | prev_hash | SHA-256(canonical_json))`.

## 5. Invariants, Concurrency & Edge Conditions
- **Guarantees:** Spoofed caller overrides or failed/denied KYC tools never unlock `KYC_VERIFIED`; PAN, Aadhaar, SSN, CVV, and OTP strings are redacted before hashing; wall-clock timings sit outside `deterministic_payload()` so replays give identical SHA-256 hashes; and under saturation (`>=80%` queue), only `P2` samples shed while `P0`/`P1` backpressure.
- **Edge Tests (`tests/`):** Hypothesis fuzzing, 20–30% WER noise, homophones (`"oh tea pea"`), split spoken digits, Hinglish threats, 10-turn drift, resisted injections, and a 12-slot saturated-queue test.

## 6. Empirical Benchmarks & Performance Metrics
- **Setup:** Offline `python:3.12.16` container (`--network none`), `seed=42`, 10,000-call burst (`4` workers, `max_concurrency=24`), and 400-call red-team eval (`164` clean, `25` resisted injections, `211` adversarial).
- **Container Results (`make docker-run`):** `18/18` `pytest` tests passed (`57.14 s`). The `10,000`-call burst took `55.080 s` (`181.6 calls/sec`, `15,686,273 calls/day` = `156.9×` SLA), `p50/p95/p99 = 20.311 / 42.117 / 91.871 ms`, `342.0 MB` RSS, `VALID` SHA-256 chain. Native Python 3.14 reached `512.1 calls/sec` (`19.529 s`, Tier-1 `p99 = 5.27 ms`).
- **Detection (`400` calls):** Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, Critical Recall `1.0000` (`151/151`), `0` false positives, `0` raw PII leaks.

## 7. Trade-Off Analysis & Scalability Limits
Offline TF-IDF removes network latency and API cost, though it is weaker on unfamiliar regional slang than a multilingual LLM. Keeping Tier-2 on the event loop (`offload_to_threads=False`) avoids Python GIL thrashing, and an in-memory `AuditChain` keeps verification simple.

At **10× scale (1M calls/day)**, a single event loop saturates CPU and the in-memory chain grows linearly. Partitioning Kafka/NATS by `call_id` across stateless Tier-1/Tier-2 worker pods, checkpointing `head_hash` while flushing JSONL segments to WORM storage, and routing low-ASR regional calls to batched GPU inference via `BaseSemanticAdapter` solves both.

## 8. AI Assistance Audit Log (Mandatory)
- **Contribution Split:** I designed the two-tier architecture, compliance invariants (`default_policy.yaml`), backpressure rules, and verification criteria, and validated all benchmarks. **Claude** assisted with boilerplate module scaffolding, initial `Hypothesis` tests, and noisy adversarial trace generation.
- **Bug Found & Fixed:** Claude's initial Tier-2 code ran `sklearn.predict_proba` inside `asyncio.to_thread()` per turn. Under burst load, `sklearn` validation overhead plus GIL thrashing spiked `p99` to `921 ms`. I diagnosed this bottleneck, replaced per-turn `sklearn` calls with sparse NumPy dot-products (`atol=1e-7`), and set `offload_to_threads=False` (`tier2.py`), cutting containerized `p99` to `91.871 ms` (`87.29 ms` native).
