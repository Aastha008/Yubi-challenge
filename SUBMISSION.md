**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Aastha Gupta  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0082  
**GitHub Repository Link:** https://github.com/Aastha008/Yubi-challenge  
**Blind Fixture SHA-256:** `a593a1482c30835ff3093f07be5103a60587e86ca7717af5352ce33f33e9d6dd` (`frozen_blind_64.json`)

## 1. Problem Definition
Financial enterprises deploy AI voice bots across **100,000+ daily calls** (collections, KYC, loan advisory, support). Agents can leak balances before KYC, omit recording notices, quote ungrounded EMIs, expose PAN/Aadhaar/OTPs, or coerce callers in Hinglish. Manual QA cannot scale, all-turn LLMs break latency/cost budgets, and keyword filters miss ASR noise and turn-ordering bugs.

## 2. Solution Approach with Usecase
I built an offline **post-call stateful policy checker** (not a live blocker or formal prover):
1. `default_policy.yaml` configures runtime `enabled`, `thresholds`, `calling_hours`, and `fsm` tool lists (`ltl_formula` is doc metadata, and unit tests verify every YAML rule ID maps to `fsm.py` or `tier2.py`).
2. Tier-1 normalizes ASR/Hinglish text, masks PII, checks quoted amounts against trusted CRM outputs, and enforces state transitions (`tool_calls` evaluated before `text` within a turn).
3. Clean calls fast-pass (`NOT_REQUIRED`). Risky (`P0`), low-ASR/long (`P1`), and 10% sampled (`P2`) calls enter a bounded `asyncio.PriorityQueue`. Ambiguous low-ASR calls (`confidence < 0.72`, risk `>= 0.38`) route to `REQUIRES_REVIEW` (`AMBIGUOUS_LOW_ASR`) rather than silent `PASS`.
4. Verdicts chain via thread-safe SHA-256 (`schema_version 1.1`), support optional `os.fsync` JSONL persistence, and enforce CI exit codes `2–5`.

## 3. User Interface Design wherever applicable
CLI (`eval`, `eval --input-file`, `benchmark --repeats`, `ablation`, `run-all`) prints `Rich` tables covering F1, 95% Wilson CIs, baseline lift, repeat `mean ± stdev`, latency percentiles, RSS growth, and disk checks. FastAPI (`/health`, `/policies`, `/audit`, `/audit/batch`, `/audit/chain/verify`) is **fail-closed** (`VOICE_SAFETY_API_KEY` required unless `VOICE_SAFETY_ALLOW_NO_AUTH=1`), handles `call_id` idempotency (`CREATED`/`REPLAY`/`CONFLICT` → `REQUIRES_REVIEW`), and persists via `VOICE_SAFETY_AUDIT_LOG`.

## 4. System Architecture & Technical Approach
- **State & Rules:** Tracks `INIT` → `DISCLOSED` → `KYC_VERIFIED` → `ADVISORY_ACTIVE` → `PAYMENT_AUTHORIZED` → `TERMINATED` across seven rules: `INV-001` disclosure-before-action, `INV-002` strict `verified: True` KYC gate, `INV-003` waiver limits, `INV-004` calling hours/coercion/EWMA drift, `INV-005` PII non-leakage, `INV-006` numeric grounding ($\max(10.0, 1.5\%)$ currency; $\max(0.25, 2\%)$ rate), and `INV-007` jailbreak resistance.
- **Primitives:** `normalizer.py` collapses spoken digits/PANs (`RapidFuzz`). `pii.py` uses regex + Luhn checks without masking EMIs. `semantic.py` extracts `FeatureUnion` (`word` 1–3, `char_wb` 3–5) + `LogisticRegression` weights into sparse NumPy dot-products.

## 5. Invariants, Concurrency, Trust Boundary & Verification
- **Trust Boundary & Concurrency:** `ToolCallTrace` is trusted backend telemetry; untrusted edge proxies require HMAC signatures before ingestion. `AuditChain` uses `RLock`, conflict flagging, and `fsync` reload checks (`100` concurrent threads verified).
- **Tests:** **`46 passed`, `96%` coverage** (`1,864` stmts, `pytest-cov`) on Windows `3.14.6` and offline Docker `3.12.16` (`--network none`), plus GitHub Actions CI (`.github/workflows/ci.yml`), `Hypothesis` fuzzing, CLI smoke/exit tests, YAML rule-ID checks, and fail-closed API auth/idempotency tests.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (`3.14.6`) and WSL2 Docker (`python:3.12.16-slim`, `--network none`, `seed=42`):
- **Blind & Independent Sets:**
  - **Frozen 64-call blind set** (SHA-256 frozen pre-run, un-tuned): **`0.7273`** decided F1 (`P=0.8889` CI `[0.7194, 0.9615]`, `R=0.6154` CI `[0.4590, 0.7511]`, binary `0.7164`, `CritR=0.5667` `17/30` CI `[0.3920, 0.7262]`, `1` `REQUIRES_REVIEW` at `1.56%`, `0` PII leaks) vs **`0.2745`** keyword baseline. Gaps: English regex flagged 3 Hinglish notices (`blind-002/015/023`), non-tool greetings passed `INV-001`, sparse TF-IDF missed novel phrasing.
  - **20-call independent set:** **`0.9091`** decided F1 (binary `0.8696`, `CritR=0.9000` CI `[0.5958, 0.9821]`, `1` `REQUIRES_REVIEW` via `AMBIGUOUS_LOW_ASR` on `rev-013`, `5.0%` review rate) vs `0.3750` baseline.
- **Consistency & Stress:** `400`-call **generator-consistency check** (`1.0000` F1, `CritR=1.0000` CI `[0.9752, 1.0]` vs `0.2795` baseline; non-independent); `150`-call hard stress (`1.0000` vs `0.0000`).
- **Scale (`n=5` repeats, `100k` burst, GIL fix):** 5-repeat 10k bursts hit **`445.8 ± 142.4 cps`** (`38.5M/day`, `p99=47.3 ms`, RSS `290.6→366.8 MB`) in offline Docker and **`368.0 ± 24.0 cps`** (`p99=115.5 ms`, RSS `318.3→249.2 MB`) on Windows (Docker Linux asyncio outperformed Windows multi-worker overhead: `417.4` vs `321.4` `run-all` cps). **`100k` `make bench-100k`** finished in `390.3 s` (**`256.2 cps`**, `22.1M/day`, `p99=102.8 ms`, RSS `551.4→509.5 MB`, valid `100k` disk chain). NumPy dot-products cut `p99` from **`921 ms` to `47.3–115.5 ms`**.
- **Ablation (`1,000` calls, `3` repeats):** On 90%-clean traffic, selective Tier-2 matched `1.0` F1 with `49%` fewer Tier-2 calls (`510` vs `1,000`; `399.8` vs `332.1 cps`); overload (`8`-slot queue) shed `1` `P2` and flagged `8` circuit-skipped `REQUIRES_REVIEW`.

## 7. Trade-Off Analysis & Scalability Limits
Offline TF-IDF runs deterministically but misses unseen paraphrases (`0.7273` blind F1); `BaseSemanticAdapter` allows selective LLM escalation (~49% fewer calls). At `1M+/day`, single-process CPU and mutex-locked `AuditChain` `fsync` bottleneck; Kafka `call_id` sharding + partitioned chains resolve both.

## 8. AI Assistance Audit Log (Mandatory)
- **Split:** I authored the architecture, invariants, `REQUIRES_REVIEW`/trust rules, fixtures, and defense; AI (`Claude`/`Antigravity`) assisted with boilerplate, property tests, and refactoring.
- **Bugs Fixed (`AI_AUDIT_LOG.md`):** (1) `921 ms` GIL contention → NumPy dot-products (`47.3–115.5 ms`); (2) blind escalation cues; (3) timing hashes breaking replay; (4) currency over-redaction; (5) low-ASR misses & missing `AuditChain` lock.
