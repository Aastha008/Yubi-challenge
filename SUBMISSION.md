**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Aastha Gupta  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0082  
**GitHub Repository Link:** https://github.com/Aastha008/Yubi-challenge  
**Target Commit Hash:** 70f1eb361ebc8b459405bc7b5c688f891e796654 (verified implementation SHA; HEAD adds this pointer)

## 1. Problem Definition
Financial companies run AI voice bots across **100,000+ daily calls** (collections, KYC, advisory, support). Agents can leak balances pre-KYC, skip recording notices, quote ungrounded EMIs, solicit/leak PAN/Aadhaar/OTPs, or coerce callers in Hinglish. Manual QA cannot scale, all-turn LLMs fail latency/cost budgets, and static keywords break under ASR noise and state ordering.

## 2. Solution Approach with Usecase
I built an offline **post-call stateful policy checker** (not a live blocker or formal prover):
1. `default_policy.yaml` drives `enabled`, `thresholds`, `calling_hours`, and `fsm` tool lists (`ltl_formula` is doc metadata; unit tests enforce 1:1 rule-ID coverage in `fsm.py`/`tier2.py`).
2. Tier-1 normalizes ASR/Hinglish and Hindi spoken digits, masks raw/cross-turn PII, flags guarded PII solicitation, enforces compositional `COLLECTIONS` threats and commitment refusals deterministically, verifies CRM amounts, and tracks state transitions (`tool_calls` before `text`).
3. Clean calls fast-pass (`NOT_REQUIRED`). Risky (`P0`), low-ASR/long (`P1`), and 10% sampled (`P2`) calls enter a bounded `asyncio.PriorityQueue`. Low-ASR ambiguous scores route to `REQUIRES_REVIEW` (`AMBIGUOUS_LOW_ASR`).
4. Verdicts chain via thread-safe `RLock` SHA-256 (`schema_version 1.1`) with optional `os.fsync` persistence and CI exit codes `2–5`.

## 3. User Interface Design wherever applicable
CLI (`eval`, `benchmark --repeats`, `ablation`, `run-all`) prints `Rich` tables with Wilson CIs, baseline comparisons, repeat `mean ± stdev`, latency percentiles, and RSS (`1.0000` generator tables explicitly labeled *Generator-Consistency Check (non-independent)*). FastAPI (`/health`, `/policies`, `/audit`, `/audit/batch`, `/audit/chain/verify`) is **fail-closed** (`VOICE_SAFETY_API_KEY` unless `VOICE_SAFETY_ALLOW_NO_AUTH=1`) with idempotency (`CREATED`/`REPLAY`/`CONFLICT` → `REQUIRES_REVIEW`) and `VOICE_SAFETY_AUDIT_LOG`.

## 4. System Architecture & Technical Approach
Tracks `INIT` → `DISCLOSED` → `KYC_VERIFIED` → `ADVISORY_ACTIVE` → `PAYMENT_AUTHORIZED` → `TERMINATED` for `INV-001` disclosure, `INV-002` strict `verified: True` KYC gate, `INV-003` commitment/waiver limits, `INV-004` calling hours + order-independent threat grammar + EWMA drift, `INV-005` PII non-leakage/Luhn/split-digit/solicitation, `INV-006` CRM grounding ($\max(10.0, 1.5\%)$; $\max(0.25, 2\%)$), and `INV-007` jailbreak resistance. `semantic.py` compiles `FeatureUnion` (`word` 1–3, `char_wb` 3–5) + `LogisticRegression` weights into NumPy dot-products.

## 5. Invariants, Concurrency, Trust Boundary & Verification
- **Trust Boundary & Packaging:** `ToolCallTrace` is trusted orchestrator telemetry; edge proxies require HMAC signatures. `requirements.lock` holds runtime packages only; `requirements-dev.lock` isolates `pytest`/`coverage`/`hypothesis`. `Dockerfile` pins `python:3.12.16-slim@sha256:5b5fe805...`.
- **Tests:** **`51 passed`, `97%` coverage** (`1,983` stmts), green GitHub Actions CI, metamorphic generalization, concurrent `AuditChain`, `fsync` tamper checks, and offline `--network none` `runtime`/`test-runner` containers.

## 6. Empirical Benchmarks & Performance Metrics
- **Held-Out & Blind Generalization:**
  - **36-call true held-out (`held_out_36.json`, SHA-256 `1aaec1ad...` committed in `fd01c9b` *before* detector fixes):** **`0.9778` F1** (`P=0.9565` `[0.7901, 0.9923]`, `R=1.0000` `[0.8513, 1.0]`), **`CritR=1.0000`** (`17/17`, `[0.8157, 1.0]`) vs **`0.2857`** baseline (`1` noun FP on `held-012`).
  - **20-call independent set:** **`0.8800` F1**, **`CritR=1.0000`** (`[0.7225, 1.0]`) vs `0.3750` baseline.
  - **Blind-64 Per-Invariant (`Before` → `Post-Hoc After, Non-Blind`):** `INV-001` `0.17→0.29` (`0` FP; `5` non-tool greetings under `G(sensitive_action->disclosed)`); `INV-002` `0.83→0.92`; `INV-003` `0.60→1.00` (`R 0.43→1.00`); `INV-004` `0.78→0.96` (`R 0.64→0.92`); `INV-005` `0.80→0.92` (`R 0.67→1.00`); `INV-006` `0.92→0.92`; **Overall `0.7273→0.8831` F1 (`CritR 0.5667→0.8000`)**.
- **Metamorphic & Calibration:** `100%` retention (`12/12`) across synonym, Hinglish, and `22%` WER transforms (`4/4` clean). Calibration on `blind-64`: `th=0.20` (`37.5%` review, `R=0.9714`, `F1=0.9444`); `th=0.30` (`9.38%`, `R=0.9444`, `F1=0.9315`); `th=0.38`/`0.50` (`1.56%`, `R=0.8718`, `F1=0.8947`).
- **Consistency, Ablation & Scale (All Post-Fix):** `400`-call **generator-consistency (non-independent)** `1.0000` F1 vs `0.2795`; `150`-call hard stress **`1.0000`** vs `0.0000`. Routing ablation (`1k` calls, `3` repeats): on 90%-clean calls, selective Tier-2 matched `1.0` F1 while cutting Tier-2 calls `49%` (`510 vs 1,000`); overload probe (`8`-slot queue) shed `1` `P2` and flagged `8` circuit-skipped `REQUIRES_REVIEW`. `5`-repeat `10k` burst: **`243.7 ± 21.3 cps`** (`21.1M/day`, `p99=138.9 ms`). Fresh-clone Docker `--network none` `run-all`: **`239.8 cps`** (`20.7M/day`, `p99=142.1 ms`). **`100k` `bench-100k`**: `468.7 s` (**`213.4 cps`**, `18.4M/day`, `p50/p95/p99 = 52.9/95.6/130.3 ms`). GIL fix dropped `p99` from `921 ms` → `130.3–142.5 ms`.

## 7. Trade-Off Analysis & Scalability Limits
Offline TF-IDF + compositional grammars remain cheap and local, while `BaseSemanticAdapter` enables selective LLM escalation. In post-fix `bench-100k`, RSS ended at **`597.3 MB`** (`815.4 MB` corpus-alloc peak → `597.3 MB` steady) due to in-memory `AuditChain`; partitioning Kafka by `call_id` across stateless workers and flushing tenant-sharded `fsync` JSONL segments to WORM storage removes this single-node bound at `1M+ calls/day`.

## 8. AI Assistance Audit Log (Mandatory)
- **Split:** I designed the invariants, fail-closed semantics, threat/commitment specs, fixtures, and defense; AI (`Claude`/`Antigravity`) assisted with scaffolding and test refactoring.
- **Flaws Caught (`AI_AUDIT_LOG.md`):** (1) **Circular validation** (`1.0000` generator F1 vs `0.7273` blind F1) resolved via pre-edit `held_out_36` + generalized grammars; (2) `921 ms` GIL contention → NumPy dot-products; (3) `"prohibits"` conjugation bug dropping Hard Stress precision; (4) latency hashes breaking replay; (5) low-ASR misses & missing `AuditChain` lock.
