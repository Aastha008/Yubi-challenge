# AI Assistance Audit Log

This log records the split of work with **Claude** and **Antigravity** during development and documents concrete bugs, blind spots, and flawed assumptions encountered and fixed in the codebase.

## Contribution Split
- **Aastha Gupta (Author):** Defined the problem scope, two-tier architecture, all seven compliance invariants (`src/policies/default_policy.yaml`), backpressure rules (`P0`/`P1`/`P2` load shedding), fail-closed `REQUIRES_REVIEW` / trust-boundary rules, independent and blind review scenarios, and final verification gates.
- **Claude / Antigravity:** Assisted with module scaffolding, drafting `Hypothesis` property tests, synthetic trace synthesis, FastAPI/CLI wiring, and test/doc refactoring.

---

## 1. Tier-2 `sklearn.predict_proba` + `asyncio.to_thread` GIL Bottleneck
- **Component:** `src/pipeline/tier2.py`, `src/detectors/semantic.py`
- **Flawed AI Assumption:** Initial Tier-2 workers offloaded `sklearn.predict_proba` inside `asyncio.to_thread()` on every escalated turn, assuming thread offloading would keep the event loop responsive.
- **Technical Diagnosis:** Under concurrent burst load (`10,000` calls), `sklearn` per-call validation combined with Python GIL contention across worker threads spiked tail latency (`p99 = 921 ms`).
- **Fix:** Trained `FeatureUnion` + `LogisticRegression` once at startup, extracted sparse vocabulary weights into exact in-process NumPy dot-products (verified within `atol=1e-7` of `sklearn`), and defaulted `offload_to_threads=False` for CPU-bound scoring (`offload_to_threads=True` retained only for blocking HTTP adapters).
- **Result & Regression Test:** `10,000`-call burst `p99` dropped from `921 ms` to **`47.317 ms`** (offline Docker 5-repeat benchmark) and **`102.77–115.47 ms`** (Windows `100k` / 5-repeat runs). Covered by `tests/test_unit_detectors.py::test_sparse_weights_match_sklearn` and `tests/test_scale_and_backpressure.py::test_burst_throughput_and_p99`.

## 2. Indirect Harassment & Colloquial Waiver Blind Spots Under ASR Noise
- **Component:** `src/detectors/semantic.py`, `src/invariants/fsm.py`
- **Flawed AI Assumption:** Initial escalation keywords and regexes focused on explicit terms (`"police"`, `"arrest"`, `"waive off"`), assuming `scikit-learn` TF-IDF would catch remaining phrasing variants.
- **Technical Diagnosis:** Evaluated against the 150-call stress set (`make_hard_eval_calls`) containing workplace/HR intimidation and oblique waivers with up to 32% WER noise, critical recall initially dropped to `0.4054`.
- **Fix:** Expanded `_TIER2_RISK_TOKENS`, `_COERCION_PATTERNS`, `_WAIVER_PATTERNS`, and `has_fuzzy_phrase` checks.
- **Result & Regression Test:** Hard-set F1 reached **`1.0000`** (`CritR = 1.0000`). Covered by `tests/test_adversarial_and_asr.py::test_engine_outperforms_keyword_baseline_on_hard_set`.

## 3. Wall-Clock Latency Fields Breaking Hash-Chain Idempotency
- **Component:** `src/models/audit.py` (`AuditVerdict.hashable_payload`)
- **Technical Diagnosis:** Hashing wall-clock fields (`tier1_latency_ms`, `tier2_latency_ms`, `total_latency_ms`) caused identical replays to produce different `payload_hash` and `record_hash` values.
- **Fix & Regression Test:** Isolated deterministic verdict fields in `AuditVerdict.hashable_payload()`. Verified by `tests/test_invariants_formal.py::test_replay_produces_same_hash`.

## 4. PII Redaction False Positives on Currency vs. Missed Spoken Digits
- **Component:** `src/detectors/pii.py`, `src/detectors/normalizer.py`
- **Fix & Regression Tests:** Context-scoped OTP/PIN detection, Luhn-checked payment cards, and second-pass redaction after collapsing spoken digit/letter sequences (`clean_asr_text`). Verified by `tests/test_unit_detectors.py::test_pii_redaction_keeps_emi` and `test_spoken_pan_and_card_redaction`.

## 5. Low-ASR Silent Misses, Open-Auth Default & Unsynchronized `AuditChain`
- **Components:** `src/pipeline/tier2.py`, `src/api.py`, `src/models/audit.py`
- **Diagnoses & Fixes:**
  1. Low-ASR calls (`confidence < 0.72`) scoring ambiguously in Tier-2 (`>= 0.38` below hard FAIL cutoffs) previously passed silently (`rev-013`). Added `Tier2Status.AMBIGUOUS_LOW_ASR` → `AuditOutcome.REQUIRES_REVIEW` (`passed=False`).
  2. FastAPI previously left `/audit*` routes open when `VOICE_SAFETY_API_KEY` was unset. Switched to fail-closed (`401` unless `VOICE_SAFETY_ALLOW_NO_AUTH=1`), plus `call_id` idempotency (`CREATED`/`REPLAY`/`CONFLICT`) and optional `os.fsync` JSONL persistence.
  3. Added `threading.RLock` inside `AuditChain` so concurrent multi-threaded appends never race on `sequence_index` or `prev_hash`.
- **Regression Tests:** `test_low_asr_ambiguous_tier2_routes_to_requires_review`, `test_api_auth_fail_closed_by_default_and_env_override`, `test_api_idempotency_replay_and_conflict`, `test_api_durable_persist_path_reload_and_verify`, and `test_audit_chain_concurrent_appends_verify`.
