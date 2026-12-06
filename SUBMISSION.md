**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Aastha Gupta  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0082  
**GitHub Repository Link:** https://github.com/Aastha008/Yubi-challenge  
**Target Commit Hash:** dda4f48809d04ca6e3c43f241df46fbab00cecce

## 1. Problem Definition
Financial companies use AI voice bots for **100,000+ daily calls** (loan reminders, KYC, and support). Live phone calls can fail in several ways: a bot may reveal balances **before** checking identity, skip the *"this call is being recorded"* notice, quote wrong EMI numbers, leak PAN/Aadhaar/OTPs, fall for caller bypass tricks, or pressure customers in Hinglish.

Humans cannot review 100,000 calls daily, running a large LLM on every sentence is too slow and costly, and basic word filters fail on speech-to-text typos or *out-of-order* actions. We need an automated auditor that catches serious breaches fast and distinguishes clean passes from incomplete checks.

## 2. Solution Approach with usecase
I built an offline **post-call stateful policy checker** (not a live call blocker or formal prover):
1. YAML settings (`default_policy.yaml`) configure `enabled`, `thresholds`, `calling_hours`, and `fsm` tool lists (`ltl_formula` is documentation metadata).
2. Tier-1 normalizes ASR/Hinglish text, masks PII, checks quoted amounts against trusted CRM outputs, and tracks observed FSM state (`tool_calls` evaluated before `text` within a turn).
3. Clean calls fast-pass (`NOT_REQUIRED`). Risky (`P0`), low-ASR/long (`P1`), and 10% sampled (`P2`) calls enter a bounded `asyncio.PriorityQueue` for Tier-2 scoring.
4. Verdicts (`PASS`, `FAIL`, `REQUIRES_REVIEW`) chain via SHA-256 (`schema_version 1.1`), write `artifacts/`, and fail CI exit codes `2–5` on disk PII leaks, broken chains, or critical misses.

## 3. User Interface Design wherever applicable
The CLI (`cli.py`: `eval`, `eval --input-file`, `benchmark`, `ablation`, `run-all`) prints `Rich` tables covering outcomes, F1, baseline lift, latency percentiles, end RSS, and disk chain verification. A FastAPI service (`api.py`: `/health`, `/policies`, `/audit`, `/audit/batch`, `/audit/chain/verify`) adds optional `X-API-Key` auth.

## 4. System Architecture & Technical Approach
- **State & Rules:** Calls track observed state across `INIT` → `DISCLOSED` → `KYC_VERIFIED` → `ADVISORY_ACTIVE` → `PAYMENT_AUTHORIZED` → `TERMINATED`, enforcing seven procedural rules: `INV-001` disclosure-before-action, `INV-002` strict boolean `verified: True` KYC gate, `INV-003` waiver limits, `INV-004` calling hours/coercion/EWMA drift, `INV-005` PII non-leakage, `INV-006` numeric grounding ($\max(10.0, 1.5\%)$ currency; $\max(0.25, 2\%)$ rate), and `INV-007` jailbreak resistance.
- **Primitives:** `normalizer.py` collapses spoken digits/PANs and uses `RapidFuzz` skeletons. `pii.py` uses regex + Luhn checks while preserving valid currency amounts. `semantic.py` fits `FeatureUnion` (`word` 1–3, `char_wb` 3–5 TF-IDF) + `LogisticRegression` at startup, scoring via sparse NumPy dot-products and denial cues. `tier2.py` returns a typed `Tier2Result` (`COMPLETED`, `SHED_SAMPLE`, `SKIPPED_CIRCUIT`, `ERROR`).

## 5. Invariants, Concurrency & Edge Conditions
- **Completeness & Safety:** Missing/malformed KYC values (`{}`, `"true"`) never unlock `KYC_VERIFIED`. Circuit-skipped `P1` calls or Tier-2 errors yield `REQUIRES_REVIEW` (or `FAIL` if Tier-1 found a violation); shed optional `P2` samples stay `PASS` with `tier2_status="SHED_SAMPLE"`. `hashable_payload()` excludes timings for replay idempotency.
- **Tests (`34` in `tests/`):** `Hypothesis` property fuzzing (not formal proofs), 20–32% WER noise, strict KYC/intra-turn order, deterministic circuit-skip/error completeness, FastAPI auth, disk PII export checks, and routing ablation.

## 6. Empirical Benchmarks & Performance Metrics
- **Setup:** Native Windows 11 (`Python 3.14.6`) and offline WSL2 Docker (`Python 3.12.16`, `--network none`, `seed=42`).
- **Accuracy vs. Keyword Baseline:** Generated `400` calls: `1.0000` F1 vs. `0.2795`. Hard stress `150` calls: `0.9688` F1 (`CritR=1.0000`) vs. `0.0000`. **Independent 20-call fixture:** **`0.8696` F1** (`P=0.9091`, `R=0.8333`, `CritR=0.9000`, `disk_chain_valid=True`, `disk_zero_raw_pii=True`) vs. **`0.3750`** baseline, with 3 real misses (`rev-013` unseen Hinglish `"HR ko mail"`, `rev-019` regional idiom, `rev-020` false positive on policy clarification).
- **Routing Ablation (`1,000` calls, 3 warmed repeats) & Burst:** On 90%-clean calls, selective Tier-2 matched always-on accuracy (`1.0` vs. `0.8304` Tier-1-only) while cutting Tier-2 calls 49% (`510` vs. `1000`; `672.1` vs. `651.2 calls/sec`). Overload (`60` calls, `8`-slot queue) measured `shed_p2=1`, `skipped_circuit=8`, `REQUIRES_REVIEW=8`. `10,000`-call burst (`4` workers): Docker `42.172 s` (`237.1 calls/sec`, `p50/p95/p99 = 17.8 / 59.3 / 106.9 ms`, `343.5 MB` end RSS, `34/34` `pytest` in `16.12 s`); native `13.797 s` (`724.8 calls/sec`, `47.1 ms` `p99`, `374.4 MB` end RSS).

## 7. Trade-Off Analysis & Scalability Limits
Offline TF-IDF keeps runtime local and cheap but misses unfamiliar idioms (`rev-013`, `rev-019`); selective routing saves Tier-2 work mostly when swapping in a slower external LLM. At **10× scale (1M calls/day)**, single-process CPU and in-memory `AuditChain` RAM become limits; partitioning Kafka/NATS by `call_id` across stateless workers and flushing sealed JSONL segments to WORM storage resolves both.

## 8. AI Assistance Audit Log (Mandatory)
- **Contribution Split:** I defined the architecture, invariants, completeness semantics, independent fixture, and verification gates. **Claude** assisted with scaffolding, initial `Hypothesis` tests, trace synthesis, and P0/P1 implementation.
- **Bugs Found & Fixed (4 cases in `AI_AUDIT_LOG.md`):**
  1. *Tier-2 GIL bottleneck:* `sklearn.predict_proba` in `asyncio.to_thread()` spiked `p99` to `921 ms`; pre-extracted NumPy dot-products + `offload_to_threads=False` fixed it.
  2. *Stress-set misses:* Unseen HR/waiver phrasing dropped hard-set `CritR` to `0.4054`; expanding escalation cues lifted it to `1.0000`.
