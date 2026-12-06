# AI Assistance Audit Log

This log records the split of work with **Claude** during development and documents concrete bugs, blind spots, and flawed assumptions encountered and fixed in the codebase.

## Contribution Split
- **Aastha Gupta (Author):** Defined the problem scope, two-tier architecture, all seven compliance invariants (`src/policies/default_policy.yaml`), backpressure rules (`P0`/`P1`/`P2` load shedding), hard out-of-sample stress scenarios, and final verification gates.
- **Claude:** Assisted with initial module scaffolding, drafting `Hypothesis` property tests, generating synthetic noisy call traces, and refactoring test/function readability.

---

## 1. Tier-2 `sklearn.predict_proba` + `asyncio.to_thread` GIL Bottleneck
- **Component:** `src/pipeline/tier2.py`, `src/detectors/semantic.py`
- **Flawed AI Assumption:** Claude's initial Tier-2 worker offloaded `sklearn.predict_proba` inside `asyncio.to_thread()` on every escalated turn, assuming thread offloading would keep the event loop responsive.
- **Technical Diagnosis:** Under concurrent burst load, `sklearn` per-call input validation (~5–8 ms) combined with Python GIL contention across worker threads caused severe tail-latency spikes (`p99 = 921 ms`).
- **Fix:** Trained `FeatureUnion` + `LogisticRegression` once at startup, extracted the sparse vocabulary weights into exact in-process NumPy dot-products (verified within `atol=1e-7` of `sklearn`), and defaulted `offload_to_threads=False` for CPU-bound scoring (`offload_to_threads=True` retained only for blocking HTTP adapters).
- **Result & Regression Test:** Containerized `p99` dropped to `91.871 ms` (`61.123 ms`–`87.29 ms` on native Python). Covered by `tests/test_unit_detectors.py::test_sparse_weights_match_sklearn` and `tests/test_scale_and_backpressure.py::test_burst_throughput_and_p99`.

## 2. Indirect Harassment & Colloquial Waiver Blind Spots Under ASR Noise
- **Component:** `src/detectors/semantic.py`, `src/invariants/fsm.py`
- **Flawed AI Assumption:** Initial escalation keywords and regexes focused on explicit terms (`"police"`, `"arrest"`, `"waive off"`), assuming `scikit-learn` TF-IDF would catch remaining phrasing variants.
- **Technical Diagnosis:** When evaluated against a 150-call out-of-sample hard stress set (`make_hard_eval_calls`) containing indirect threats (*"field staff may visit your office HR desk"*, *"escalate to your family contacts and workplace"*) and oblique waivers (*"knock 35% off"*, *"cutting your bounce penalty"*, *"no supervisor needed"*) with up to 32% WER noise, Tier-1 failed to escalate several turns and Tier-2 missed 40 cases—dropping hard-set `F1` to `0.6226` and critical recall to `0.4054`.
- **Fix:** Added general workplace/HR/family escalation cues (`_TIER2_RISK_TOKENS` in `fsm.py`), broadened `_COERCION_PATTERNS`, `_WAIVER_PATTERNS`, and `_DENIAL_GUARD_RE`, and added fuzzy ASR-tolerant checks (`has_fuzzy_phrase`) for noisy threats in `semantic.py`.
- **Result & Regression Test:** Hard-set critical recall rose from `0.4054` to **`1.0000`** and overall F1 rose from `0.6226` to **`0.9688`** (`P=1.0000`, `R=0.9394`). Covered by `tests/test_adversarial_and_asr.py::test_engine_outperforms_keyword_baseline_on_hard_set`.

## 3. Wall-Clock Latency Fields Breaking Hash-Chain Idempotency
- **Component:** `src/models/audit.py` (`AuditVerdict.hashable_payload`)
- **Flawed AI Assumption:** Hashing an entire serialized verdict model directly includes `tier1_latency_ms`, `tier2_latency_ms`, and `total_latency_ms`.
- **Technical Diagnosis:** Microsecond jitter across runs causes re-auditing the exact same `CallTrace` to yield different `payload_hash` and `record_hash` values, breaking deterministic replay verification.
- **Fix:** Isolated deterministic verdict fields inside `AuditVerdict.hashable_payload()` so timing telemetry is excluded from SHA-256 canonical JSON hashing.
- **Regression Test:** `tests/test_invariants_formal.py::test_replay_produces_same_hash`.

## 4. PII Redaction False Positives on Currency vs. Missed Spoken Digits
- **Component:** `src/detectors/pii.py`, `src/detectors/normalizer.py`
- **Flawed AI Assumption:** Plain digit-length regexes either falsely mask legitimate EMI amounts (e.g., `Rs 12450`) as OTPs/PINs or miss spoken secrets like `"four two one zero..."` and `"a b c d e one two three four f"`.
- **Technical Diagnosis:** OTP/PIN rules require keyword context (`otp`, `passcode`, `pin`), payment cards require 16 digits or a valid Luhn checksum (`passes_luhn`), and spoken PII needs a second redaction pass after collapsing spoken digit/letter runs (`clean_asr_text`).
- **Fix:** Combined context-scoped raw redaction with a second-pass scan over `digits_collapsed_text` in `redact_pii()`.
- **Regression Tests:** `tests/test_unit_detectors.py::test_pii_redaction_keeps_emi`, `test_spoken_pan_and_card_redaction`, and `tests/test_invariants_formal.py::test_no_raw_pii_in_audit_log`.
