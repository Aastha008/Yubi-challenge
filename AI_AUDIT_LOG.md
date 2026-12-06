# AI Assistance Audit Log

This log records the split of work with **Claude** and **Antigravity** during development and documents concrete bugs, blind spots, and flawed assumptions encountered and fixed in the codebase.

## Contribution Split
- **Aastha Gupta (Author):** Defined the problem scope, two-tier architecture, all seven compliance invariants (`src/policies/default_policy.yaml`), backpressure rules (`P0`/`P1`/`P2` load shedding), fail-closed `REQUIRES_REVIEW` / trust-boundary rules, held-out/independent review scenarios, and final verification gates.
- **Claude / Antigravity:** Assisted with module scaffolding, drafting `Hypothesis` property tests, synthetic trace synthesis, FastAPI/CLI wiring, and test/doc refactoring.

---

## 1. Circular Validation (`1.0000` Generator F1 vs. `0.7273` True Blind F1)
- **Components:** `src/adversarial/generator.py`, `src/detectors/semantic.py`, `src/invariants/fsm.py`
- **Flawed AI Assumption:** Early synthetic corpora (`make_test_calls`, 400 calls) achieved `1.0000` F1 against the detector because both the generator and detector rules were drafted by AI from overlapping template assumptions—creating circular validation rather than true generalization evidence.
- **Technical Diagnosis:** When evaluated on a freshly authored SHA-256 frozen 64-call blind set (`frozen_blind_64.json`) before touching detectors, F1 dropped to `0.7273` and critical recall to `0.5667`: `INV-001` hit `0.17` F1 (narrow English `_DISCLOSURE_CUES` and `_ACCOUNT_DATA_PATTERNS`), `INV-003` hit `0.43` recall (Tier-1 checked only `%` waivers), `INV-004` hit `0.64` recall (word-order-sensitive threat regexes), and `INV-005` hit `0.67` recall (missed PII solicitation).
- **Fix & Protocol:** First froze a brand-new 36-call domain fixture (`held_out_36.json` + `.sha256`) in git history prior to detector edits; then broadened `INV-001` disclosure/account patterns (`semantic.py`), generalized `INV-003` promises with denial guards (`fsm.py`), replaced fixed threat phrases with a compositional target+verb+conditional grammar enforced deterministically in Tier-1 for `COLLECTIONS` (`fsm.py`), added Hindi spoken digits + cross-turn split-digit checks + PII solicitation (`normalizer.py`, `pii.py`), and added metamorphic + review-calibration tests (`tests/test_metamorphic_generalization.py`).
- **Result:** On the untouched `held_out_36.json` commit, F1 reached **`0.9778`** (`CritR = 1.0000`, `95% CI [0.8157, 1.0]`). Generator metrics are now explicitly labeled **Generator-Consistency Check (non-independent)**.

## 2. Tier-2 `sklearn.predict_proba` + `asyncio.to_thread` GIL Bottleneck
- **Component:** `src/pipeline/tier2.py`, `src/detectors/semantic.py`
- **Diagnosis & Fix:** Offloading `sklearn.predict_proba` via `asyncio.to_thread()` triggered GIL contention (`p99 = 921 ms`). Extracting trained weights into sparse NumPy dot-products with `offload_to_threads=False` cut post-fix `p99` to `130.3–142.5 ms` (`bench-100k` `130.3 ms`, `bench5` `138.9 ms`, Docker `run-all` `142.1 ms`). Covered by `test_sparse_weights_match_sklearn` and `test_burst_throughput_and_p99`.

## 3. Indirect Harassment, Waiver Blind Spots & Negation Conjugation Bugs
- **Component:** `src/detectors/semantic.py`, `src/invariants/fsm.py`
- **Diagnosis & Fix:** Hard-stress negation `"our policy strictly prohibits recovery visits to your workplace or informing HR"` initially false-flagged `INV-004` (`P = 0.7949`) because `_THREAT_NEGATION_RE` matched `prohibited` but missed `prohibits`. Generalizing to `prohibit\w*` restored Hard Stress F1 to **`1.0000` (`CritR = 1.0000`)**.

## 4. Wall-Clock Latency Fields Breaking Hash-Chain Idempotency
- **Component:** `src/models/audit.py` (`AuditVerdict.hashable_payload`)
- **Fix & Regression Test:** Excluded latency telemetry from canonical JSON hashing so replays match SHA-256 hashes identically (`test_replay_produces_same_hash`).

## 5. PII Redaction vs. Currency Over-Masking, Split Digits & Spoken Hindi Numbers
- **Component:** `src/detectors/pii.py`, `src/detectors/normalizer.py`, `src/invariants/fsm.py`
- **Fix & Regression Tests:** Scoped OTP/PIN to credential context, enforced Luhn card validation, restricted Hindi `"do"`/`"no"` collapse to active digit runs so `"please do not pay"` stays untouched, and added cross-turn digit stitching + guarded PII solicitation (`test_spoken_english_and_hindi_digits_aadhaar_444_luhn_and_solicitation`, `test_cross_turn_split_digits_disclosure_commitment_and_threat_grammar`).

## 6. Fail-Closed API Auth, Idempotency & Thread-Safe `AuditChain`
- **Components:** `src/api.py`, `src/models/audit.py`, `src/pipeline/tier2.py`
- **Fix & Regression Tests:** Required `VOICE_SAFETY_API_KEY` (unless `VOICE_SAFETY_ALLOW_NO_AUTH=1`), added `AuditChain.append_idempotent()` (`CREATED`/`REPLAY`/`CONFLICT`), `threading.RLock`, `os.fsync` JSONL persistence, and `AMBIGUOUS_LOW_ASR` routing (`test_api_auth_fail_closed_by_default_and_env_override`, `test_api_idempotency_replay_and_conflict`, `test_audit_chain_concurrent_appends_verify`).
