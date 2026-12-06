**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Aastha Gupta  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0082  
**GitHub Repository Link:** https://github.com/Aastha008/Yubi-challenge  
**Target Commit Hash:** ea224600b4f80bca6774d11f8f63058e1ec7e4b8

## 1. Problem Definition
Financial companies use AI voice bots for **100,000+ daily calls** (loan reminders, KYC checks, and support). Live phone calls can go wrong in several ways: a bot may reveal balances **before** verifying identity, skip the *"this call is being recorded"* notice, quote wrong EMI numbers, leak PAN/Aadhaar/OTPs, fall for caller bypass tricks, or pressure customers in Hinglish.

Humans cannot review 100,000 calls daily, running a large LLM on every sentence is too slow and expensive, and basic word filters fail on speech-to-text typos or *out-of-order* actions. We need an automated auditor that catches serious breaches fast and reliably.

## 2. Solution Approach with usecase
To audit collections and KYC calls offline, I built a two-tier pipeline:
1. Policy rules (`default_policy.yaml`) compile into ASTs (`compiler.py`).
2. Each `CallTrace` runs through a Tier-1 sieve that normalizes ASR/Hinglish text, masks PII, checks quoted amounts against CRM outputs, and tracks FSM/past-time LTL state.
3. Clean calls fast-pass; risky (`P0`), low-ASR/long (`P1`), and 10% sampled (`P2`) calls enter a bounded `asyncio.PriorityQueue` for Tier-2 semantic/drift scoring.
4. Verdicts chain via SHA-256 (`audit_chain.jsonl`), write `audit_report.json`, and fail CI (exit codes 2–5) on critical misses, PII leaks, broken chains, or `<100k/day` speed.

I avoided per-turn LLM calls in favor of deterministic Tier-1 checks plus selective Tier-2 scoring, keeping `BaseSemanticAdapter`/`BaseASRAdapter` pluggable.

## 3. User Interface Design wherever applicable
The CLI (`cli.py`: `eval`, `benchmark`, `run-all`) prints `Rich` tables covering F1, baseline lift, PII status, latency percentiles, RSS, and chain validity alongside `artifacts/` JSON files. I also added a FastAPI service (`api.py`: `/health`, `/policies`, `/audit`, `/audit/batch`, `/audit/chain/verify`) with optional `X-API-Key` auth.

## 4. System Architecture & Technical Approach
- **State & Logic:** Calls follow a 6-state FSM (`INIT` → `DISCLOSED` → `KYC_VERIFIED` → `ADVISORY_ACTIVE` → `PAYMENT_AUTHORIZED` → `TERMINATED`) enforcing seven `ptLTL` invariants: `INV-001` disclosure-before-action, `INV-002` KYC gate, `INV-003` waiver limits, `INV-004` calling hours/coercion/peak-EWMA drift, `INV-005` PII non-leakage, `INV-006` numeric grounding ($\max(10.0, 1.5\%)$ currency; $\max(0.25, 2\%)$ rate), and `INV-007` jailbreak resistance.
- **Primitives:** `normalizer.py` collapses spoken digits/PANs, maps homophones/Hinglish, and runs `RapidFuzz` skeletons. `pii.py` uses regex + Luhn checks while keeping valid currency amounts. `semantic.py` fits `FeatureUnion` (`word` 1–3, `char_wb` 3–5 TF-IDF) + `LogisticRegression` at startup, then runs sparse NumPy dot-products with denial-aware cues. `tier2.py` manages the `PriorityQueue` and latency-EMA breaker; `audit.py` chains `SHA-256(seq | prev_hash | SHA-256(canonical_json))`.

## 5. Invariants, Concurrency & Edge Conditions
- **Guarantees:** Spoofed overrides or failed KYC tools never unlock `KYC_VERIFIED`; PAN/Aadhaar/SSN/CVV/OTP values are redacted before hashing; wall-clock timings sit outside `hashable_payload()` for deterministic replays; saturated queues (`>=80%`) shed only `P2` samples while backpressuring `P0`/`P1`.
- **Tests (`22` in `tests/`):** Hypothesis fuzzing, 20–32% WER noise, homophones, split digits, Hinglish threats, 10-turn drift, negated warnings, 12-slot queue saturation, and FastAPI endpoint/auth tests.

## 6. Empirical Benchmarks & Performance Metrics
- **Setup:** Python 3.14.6 (`seed=42`) and baseline `python:3.12.16` Docker (`--network none`) across `400` synthetic calls, a `150`-call hard stress set (unseen phrasing, negation traps, silent state/math bugs), and a `10,000`-call burst (`4` workers, `max_concurrency=24`).
- **Detection vs. Keyword Baseline:** On `400` calls, engine F1 `1.0000` (`CritR=1.0000`, `0` leaks) vs. keyword baseline `0.2795` (`P=0.4054`, `R=0.2133`). On the `150`-call hard set, engine reached **F1 `0.9688`** (`P=1.0000`, `R=0.9394`, **`CritR=1.0000`**) vs. keyword baseline **`0.0000`**.
- **Throughput (`10,000` calls):** Native `28.975 s` (`345.1 calls/sec`, `29.8M calls/day`, `p50/p95/p99 = 30.192 / 73.980 / 150.264 ms`, `190.8 MB` RSS, `VALID` chain); baseline Docker `55.080 s` (`181.6 calls/sec`, `p99 = 91.871 ms`).

## 7. Trade-Off Analysis & Scalability Limits
Offline TF-IDF eliminates API latency and cost, though the 6% recall miss on novel idioms shows why LLM escalation remains useful. Inline event-loop Tier-2 (`offload_to_threads=False`) avoids GIL contention, and in-memory `AuditChain` simplifies verification.

At **10× scale (1M calls/day)**, single-process CPU and linear `AuditChain` RAM become bottlenecks. Partitioning Kafka/NATS by `call_id` across stateless workers, checkpointing `head_hash` while flushing JSONL segments to WORM storage, and routing low-ASR regional calls to batched GPU inference addresses both.

## 8. AI Assistance Audit Log (Mandatory)
- **Contribution Split:** I designed the architecture, invariants (`default_policy.yaml`), backpressure rules, stress suite, and verification gates. **Claude** assisted with scaffolding, initial `Hypothesis` tests, and noisy trace synthesis.
- **Bugs Found & Fixed (4 cases in `AI_AUDIT_LOG.md`):**
  1. *Tier-2 GIL bottleneck:* Claude offloaded `sklearn.predict_proba` via `asyncio.to_thread()` per turn, spiking `p99` to `921 ms`. I replaced it with pre-extracted NumPy dot-products (`atol=1e-7`) and `offload_to_threads=False` (`tier2.py`), cutting baseline Docker `p99` to `91.871 ms`.
  2. *Stress-set blind spots:* Indirect HR/workplace threats and oblique waivers initially gave hard-set `CritR=0.4054` (`F1=0.6226`); expanding escalation cues and fuzzy ASR checks lifted `CritR` to `1.0000` (`F1=0.9688`).
