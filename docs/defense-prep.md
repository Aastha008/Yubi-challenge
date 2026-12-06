# Technical Defense Prep — Voice Safety & Invariant Verifier

Prepared for staff-engineer design review and modified-constraint questioning (20% rubric weight).

## 1. Real-Time Blocking vs. Post-Call Auditing
- **Q:** *Why not block unsafe agent speech mid-stream instead of post-call batch auditing?*
- **A:** Blocking mid-stream adds end-to-end TTS/ASR round-trip jitter if a heavy model sits on the audio path, whereas post-call batch auditing verifies full cross-turn context and cryptographic hash-chain sealing offline (`--network none`). However, **Tier-1 FSM & PII regexes run in < 1 ms per call**, so the exact same `ComplianceFSMVerifier` state machine can run inline as a streaming token-buffer guardrail on `TTS_PRE_EMIT` in front of speech synthesis without changing any rule definitions.

## 2. Scaling to 1,000,000+ Calls/Day & Horizontal Sharding
- **Q:** *Your current single-process benchmark proves 100k+ daily SLA. How do you scale 10x–20x to 1M–2M calls/day?*
- **A:** Because `VoiceSafetyPipeline.audit_call` evaluates each `CallTrace` independently (`ComplianceFSMVerifier` instantiates per-call state), the compute path scales linearly across Kafka consumer partitions keyed by `call_id`. The single-chain bottleneck (`AuditChain` sequential `prev_hash` linkage and JSONL `fsync`) is sharded by tenant/region (`chain_shard = hash(tenant_id, date) % K`) and backed by PostgreSQL/append-only WAL or Kafka compacted topics rather than a single mutex-guarded file.

## 3. Why Selective Tier-2 Routing Beats Both Tier-1-Only and Always-On LLM
- **Q:** *Why run an offline TF-IDF + LogisticRegression classifier (`OfflineSemanticClassifier`) selectively instead of pure regex or an LLM on every turn?*
- **A:** Pure regex (`tier1_only`) misses paraphrased coercion and Hinglish threats without fixed keywords, while running an LLM (`70B` or even `7B`) on every turn breaks latency/cost budgets at 100k–1M calls/day. Escalating only borderline ASR confidence (`min_asr_confidence < 0.72`), coercive prosody (`anger >= 0.72`), long conversations (`>= 6` turns), or suspicious turns routes a smaller subset to Tier-2 while keeping Tier-1 fast. Note: TF-IDF cannot resolve deep sarcasm or indirect multi-sentence metaphors—those remain documented residual risks.

## 4. Intra-Turn Tool-Before-Speech Ordering Contract
- **Q:** *What happens if an `AGENT` turn contains both a `verify_otp` tool call and account-balance speech in the same turn object?*
- **A:** By explicit ingestion contract in `ComplianceFSMVerifier.check_call`, `tool_calls` attached to `turn_index` are processed **before** evaluating that turn's speech text, assuming the runtime executed the verification tool prior to generating the reply. If an upstream logger batches tool events asynchronously *after* agent speech into the same `turn_index`, that creates a timestamp skew risk requiring sub-turn millisecond ordering in the producer.

## 5. Why ToolCallTrace Is a Trusted Input (Trust Boundary)
- **Q:** *Could a prompt-injected caller or compromised edge proxy fake `"verified": true` in `ToolCallTrace`?*
- **A:** Caller speech cannot transition KYC state (`ComplianceFSMVerifier` strictly ignores transcript claims like "my OTP is verified" and checks only `ToolCallTrace` objects with `status == SUCCESS` and `result.get("verified") is True`). We assume `ToolCallTrace` originates from trusted backend orchestration telemetry; untrusted proxies would require platform-signed HMAC verification on each `ToolCallTrace` event before audit ingestion.

## 6. Fail-Closed Outcomes: `REQUIRES_REVIEW`, Circuit Breaker, and Low-ASR Uncertainty
- **Q:** *Why do circuit-skipped calls and low-ASR ambiguous calls return `REQUIRES_REVIEW` (`passed=False`) instead of `PASS`?*
- **A:** Under backpressure or ASR degradation, silently returning `PASS` masks compliance risk ("green-washing" unverified calls). Instead:
  - Priority `P0` calls (critical flags / VIP compliance risk) bypass load shedding; Priority `P2` calls shed/circuit-skip only the **optional** Tier-2 step, never Tier-1 FSM checks.
  - Any call with incomplete Tier-2 (`SHED_SAMPLE`, `SKIPPED_CIRCUIT`, `ERROR`) or **low ASR confidence + borderline Tier-2 risk** (`min_asr_confidence < 0.72` and `max_risk_score >= 0.38` -> `Tier2Status.AMBIGUOUS_LOW_ASR`) and no hard violation is escalated to `AuditOutcome.REQUIRES_REVIEW` (`passed=False`).

## 7. Statistical Validity & Wilson Confidence Intervals on Small Evaluation Sets
- **Q:** *Why quote 95% Wilson intervals and keep two separate unseen fixtures (`independent_review_set.json` + `frozen_blind_64.json`) instead of just generated data?*
- **A:** High F1 (`1.0000`) on synthetic generator data only proves **generator-consistency**, not real-world generalization, because the generator and rules share author priors. Small curated sets (`n = 20`) have wide uncertainty bounds (e.g., 95% Wilson CI spans roughly 30+ percentage points on small recall denominators), so freezing a second larger 64-call fixture via SHA-256 (`frozen_blind_64.sha256`) **before** scoring—without editing detectors afterwards—prevents post-hoc overfitting.

## 8. The `921 ms` p99 GIL Contention Fix
- **Q:** *What caused the initial `921 ms` p99 tail latency in early benchmarking, and how was it fixed?*
- **A:** Offloading `sklearn.predict_proba` via `asyncio.to_thread()` triggered GIL contention and temporary array allocation spikes during `10,000`-call burst submission (`p99 = 921 ms`). Extracting trained `FeatureUnion` + `LogisticRegression` weights into sparse NumPy dot-products with `offload_to_threads=False` and EMA circuit-breaker gating cut post-fix burst `p99` to `130.3–142.5 ms` (`130.3 ms` in `100k`, `138.9 ms` in `5`-repeat `10k`, `142.1 ms` in fresh-clone offline Docker `run-all`).

## 9. Idempotency, Conflict Detection, and Chain Tamper Evidence
- **Q:** *What happens if an upstream Kafka consumer retries the same `call_id` or sends mutated turns under an existing `call_id`?*
- **A:** `AuditChain.append_idempotent` hashes the normalized `CallTrace` (`trace_fingerprint`). An exact duplicate (`REPLAY`) returns the original `AuditRecord` without extending or forking the hash chain; a mismatched payload for an already-audited `call_id` (`CONFLICT`) appends a forced `AuditOutcome.REQUIRES_REVIEW` record flagging `conflicting_duplicate_call_id`. Optional `persist_path` appends JSONL records with `os.fsync` and validates sequence/hash linkage on restart.

## 10. Candidate vs. AI Ownership Split
- **Q:** *Which parts of this repo did you design vs. generate with AI coding assistants?*
- **A:** Full breakdown is documented in `AI_AUDIT_LOG.md`: the candidate authored the core compliance invariants (`INV-001`–`INV-007`), FSM state model, threat model, fail-closed `REQUIRES_REVIEW` semantics, independent adversarial test cases, and manual failure audits; AI assistants (`Claude` / `Antigravity`) accelerated pydantic boilerplate, CLI/FastAPI wiring, benchmark harness scaffolding, and refactoring.
