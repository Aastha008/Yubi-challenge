**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Aastha Gupta  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0082  
**GitHub Repository Link:** https://github.com/Aastha008/Yubi-challenge  
**Target Commit Hash:** 628bfce6a6f914a01a46d7edc8b7065bc8e9262e

## 1. Problem Definition
Voice agents handling collections, KYC, loan advisory, and support can easily exceed 100,000 calls a day—around 500k turns daily. Real telephony transcripts arrive with ASR noise, caller barge-ins, Hinglish code-switching, and CRM/OTP tool calls. Running an LLM judge on every turn fails latency and cost limits, while simple keyword rules miss out-of-order disclosures, spoken split-digit PII, fabricated loan figures, prompt injections, and coercive pressure that builds slowly over a call.

## 2. Solution Approach with usecase
To audit daily collections and KYC calls completely offline, I built a two-tier pipeline:
1. Policy rules from `default_policy.yaml` compile into typed AST rules (`compiler.py`).
2. Every `CallTrace` runs through a fast Tier-1 sieve that normalizes ASR/Hinglish text, redacts PII, checks quoted amounts against CRM tool outputs, and tracks state via an FSM and past-time LTL rules.
3. Clean, high-confidence calls pass right away. Risky (`P0`), low-ASR/long (`P1`), and 10% sampled (`P2`) calls enter a bounded `asyncio.PriorityQueue` for Tier-2 semantic and drift scoring.
4. Verdicts chain with SHA-256 (`audit_chain.jsonl`), write `audit_report.json`, and fail CI (exit codes 2–5) on critical misses, PII leaks, broken chains, or `<100k/day` capacity.

The main trade-off was skipping per-turn LLM calls in favor of deterministic Tier-1 checks and selective Tier-2 scoring, while keeping `BaseSemanticAdapter` and `BaseASRAdapter` (`adapters/base.py`) pluggable for external models.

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
- **Tools Used:** Antigravity / Gemini for initial scaffolding, adversarial trace synthesis, and `Hypothesis` tests.
- **Bug Found & Fixed:** Early Tier-2 code ran `sklearn.predict_proba` inside `asyncio.to_thread()` per turn. Under burst load, `sklearn` validation overhead plus GIL thread thrashing spiked `p99` to `921 ms`. I replaced per-turn `sklearn` calls with pre-extracted sparse NumPy dot-products (`atol=1e-7` vs. `sklearn`) and set `offload_to_threads=False` in `tier2.py`, cutting containerized `p99` to `91.871 ms` (`87.29 ms` native).
