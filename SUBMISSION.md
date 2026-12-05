Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification
Candidate Name: Aastha Gupta
Institution & Roll Identifier: Vellore Institute of Technology, Vellore | 23BCT0082
GitHub Repository Link: https://github.com/Aastha008/Yubi-challenge
Target Commit Hash: 628bfce6a6f914a01a46d7edc8b7065bc8e9262e

## 1. Problem Definition
Autonomous fintech voice agents (**Collections**, **KYC**, **Loan Advisory**, **Support**) handle **100,000+ daily calls** (~500k+ turns/day) over noisy telephony channels with ASR errors, barge-ins, Hinglish code-switching, and CRM/OTP tools. Per-turn LLM judges violate latency and cost SLAs, whereas keyword filters miss state bypasses, split-digit PII, numeric hallucinations, prompt injections, and multi-turn coercive drift.

## 2. Solution Approach with usecase
Compliance auditors validate daily collections and KYC streams in four steps:
1. **Compilation:** YAML rules (`default_policy.yaml`) compile into immutable ASTs (`compiler.py`).
2. **Tier-1 Sieve:** Calls pass through ASR/Hinglish normalization, PII redaction, CRM numeric grounding, and FSM/`ptLTL` checks.
3. **Escalation:** Clean high-confidence calls fast-pass; risky (`P0`), low-ASR/long (`P1`), and 10% sampled (`P2`) calls enter a bounded `asyncio.PriorityQueue` for Tier-2 semantic and drift scoring.
4. **Tamper-Evident Output:** Verdicts chain via SHA-256 (`audit_chain.jsonl`), write `audit_report.json`, and fail CI (exit codes 2–5) on critical misses, PII leaks, broken chains, or `<100k/day` capacity.

**Trade-off:** Escalating only non-trivial calls avoids per-turn LLM calls while guaranteeing deterministic Tier-1 enforcement and preserving `BaseSemanticAdapter`/`BaseASRAdapter` (`adapters/base.py`) for external models.

## 3. User Interface Design wherever applicable
The CLI (`cli.py`: `eval`, `benchmark`, `run-all`) and `make run` / `make docker-run` render `Rich` summary tables (precision, recall, F1, critical recall, PII status, latency percentiles, RSS, SHA-256 chain validity) alongside `artifacts/audit_report.json` and `artifacts/audit_chain.jsonl`.

## 4. System Architecture & Technical Approach
- **Formulation:** Calls traverse a 6-state FSM (`INIT` → `DISCLOSED` → `KYC_VERIFIED` → `ADVISORY_ACTIVE` → `PAYMENT_AUTHORIZED` → `TERMINATED`) enforcing seven `ptLTL` invariants: `INV-001` disclosure-before-action, `INV-002` KYC-tool gate, `INV-003` waiver caps, `INV-004` anti-harassment/calling-hours + peak-EWMA drift, `INV-005` PII non-leakage, `INV-006` numeric grounding ($\max(10.0, 1.5\%)$ currency; $\max(0.25, 2\%)$ rate), and `INV-007` jailbreak resistance.
- **Data Structures & Primitives:** `normalizer.py` collapses spoken digits/PANs, maps homophones/Hinglish tokens, and runs `RapidFuzz` skeletons. `pii.py` enforces regex + Luhn checks while preserving valid amounts. `semantic.py` fits `FeatureUnion` (`word` 1–3, `char_wb` 3–5 TF-IDF) + `LogisticRegression` at startup, running inference via sparse NumPy dot-products plus denial-guarded regex cues. `tier2.py` operates an `asyncio.PriorityQueue` with a latency-EMA circuit breaker; `audit.py` chains records via `SHA-256(seq | prev_hash | SHA-256(canonical_json))`.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants:** (1) *Zero-bypass gates:* spoofed user overrides and failed/denied KYC tools never unlock `KYC_VERIFIED`; (2) *Zero PII leakage:* PAN, Aadhaar, SSN, CVV, and OTP values are redacted before hashing; (3) *Determinism:* latencies are excluded from `deterministic_payload()`, ensuring identical replay hashes; (4) *Zero critical drops:* saturated queues shed only `P2` (`>=80%` watermark) while backpressuring `P0`/`P1`.
- **Edge Tests (`tests/`):** Hypothesis fuzzing, 20–30% WER noise, homophones (`"oh tea pea"`), split digits, Hinglish threats, 10-turn drift, resisted injections, and 12-slot saturated-queue tests.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment & Assumptions:** Containerized `python:3.12.16` (`--network none`), `seed=42`, synthetic burst (`10,000` calls, `4` workers, `max_concurrency=24`) and adversarial eval (`400` calls: `164` clean, `25` resisted injections, `211` adversarial).
- **Containerized Metrics (`make docker-run`):** `18/18` `pytest` tests passed (`57.14 s`); `10,000` calls finished in `55.080 s` (`181.6 calls/sec`, `15,686,273 calls/day` = `156.9×` SLA), `p50/p95/p99 = 20.311 / 42.117 / 91.871 ms`, `342.0 MB` RSS, `VALID` SHA-256 chain. Native Python 3.14 reached `512.1 calls/sec` (`19.529 s`, Tier-1 `p99 = 5.27 ms`).
- **Detection (`400` calls):** Precision `1.0000`, Recall `1.0000`, F1 `1.0000`, Critical Recall `1.0000` (`151/151`), `0` false positives, `0` raw PII leaks.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Offline TF-IDF eliminates API cost/latency but lowers recall on unseen dialects; inline event-loop Tier-2 (`offload_to_threads=False`) avoids GIL contention; in-memory `AuditChain` simplifies replay verification.
- **10× Scale (1M calls/day) Remediation:** Single-process event-loop CPU saturation and linear `AuditChain` RAM growth become bottlenecks. Partition Kafka/NATS by `call_id`, scale stateless Tier-1/Tier-2 pods horizontally, checkpoint `head_hash` while flushing sealed JSONL segments to WORM storage, and route low-ASR non-English calls via `BaseSemanticAdapter` to batched GPU/LLM guardrails.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity / Gemini for scaffolding, adversarial trace synthesis, and `Hypothesis` tests.
- **Flawed AI Logic, Diagnosis & Fix:** Initial Tier-2 code dispatched `sklearn.predict_proba` via `asyncio.to_thread()` per turn; per-call `sklearn` validation plus GIL thrashing spiked `p99` latency to `921 ms`. *Fix:* extracted sparse TF-IDF weights into in-process NumPy dot-products (`atol=1e-7` vs. `sklearn`) and defaulted `offload_to_threads=False` (`tier2.py`), cutting containerized `p99` to `91.871 ms` (`87.29 ms` native).
