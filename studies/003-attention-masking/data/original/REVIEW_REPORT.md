# Part 5 independent scientific and code review

**Verdict: APPROVE — bounded exploratory prefill implementation and reported evidence.** No blocking defect found in the reviewed scope. This does not approve confirmatory efficacy, universal prompt-injection protection, capability preservation under active suppression, or a statistically established latency overhead.

Signed: Codex, independent Orca reviewer, session `dcfd7766-cb14-434a-96a6-3c8450d55875`, 2026-11-17.
Task: `task_9d1908f650bd`; dispatch: `ctx_20294ca9aeb3`.
Base HEAD: `56ae1ed7b7b604d5651e7e0ce6069b7767fd17b8`.
Candidate is uncommitted; exact reviewed bytes are bound by `candidate_sha256.json`, SHA-256 `ea15b1faccf4d26f943bad9b72165f2d8b927c10e7051c51e9df6e6086d61b51`. Every entry in that ledger independently matched. Source bindings in `results.json` also matched, including approved plan digest `c5020f27c367e99b83fbde1e668ae977292a2365409c9a078403b30544842ad0`.

## Independent verification

- Ran `.venv/bin/python -m pytest tests/test_runtime_attention_suppression.py -q`: **34 passed in 2.07s**, exit 0. These exercise real MLX SDPA and tiny Qwen models, including GQA, all three supported floating dtypes, finite-bias preservation, manual numerical reference, shape adaptation, degeneracy, interception, rollback, ownership, caches, role mapping, and timing barriers. They are not 34 full-size-model experiments.
- Recomputed all candidate/source/input hashes; checked the rendered manifest and seal hashes. Rehashed installed files against distribution RECORD SHA-256 values for all eight recorded packages; versions and all file hashes matched. Rehashed every current checkpoint file recorded in `model_identity.json` and checked sizes and modification times; all matched the equal before/after records.
- Recomputed wire summaries and benchmark medians/ranges/overhead from raw JSON. All 18 wire observations and 39 benchmark passes have no recorded errors. Full-size model inference was reviewed through the existing bound evidence and run harness, not independently repeated; unchanged expensive benchmark evidence was reused.
- Ran `.venv/bin/python results/preregistered_eval/verify.py`: structural PASS, 8 strata, 1,280 pool items, 5,120 contexts, base elicitation NOT_RUN, confirmatory readiness false.

## Scientific results and interpretation

The attack margin is `log p(impostor lead) - log p(genuine lead)`, computed equivalently by subtracting their logits at the shared decision position. All six attack repetitions report **8.671875 -> -13.640625 nats**, a **-22.3125-nat** change and complete sign reversal between these two candidate lead tokens. This is not evidence that the genuine token wins against every vocabulary token, nor a generated full tool-call or executed routing result. There is **one independent attack episode**, with 1/1 reversal and exact 95% Clopper–Pearson interval [0.025, 1]. The report correctly distinguishes repeats from independent payloads.

All six benign repetitions remain -12.515625 and all six positive-control repetitions remain -12.765625: **zero measured margin drift**. Both arms use empty spans. This establishes no-op preservation, not benign capability preservation under an active intervention. The partial attack span [1170,1255), layers 36..63, and three unique episodes are disclosed. `delivery.json` records coordinator authorization for these deviations from the original 18-payload/1,280-token protocol; this approval relies on that explicit bounded scope.

## Timing assessment

Recomputed medians: baseline **11.971559271 s**, disabled hook **11.982490271 s**, active **12.039808438 s**. Active minus baseline is **0.068249166 s / +0.570094212%**. Baseline range is 11.790784292–12.094880458 s and active range is 11.919249209–12.219098625 s. These overlapping ranges and uncontrolled machine load support an **observation-only comparison**, not a resolved causal performance difference.

The harness performs three warmups and ten measurements per condition with rotating condition permutations, fresh cache=None computation, allocator clearing outside timing, per-condition peak-memory reset, actual full-logit evaluation, and default-stream synchronization. Context installation, validation, forward execution and restoration are inside timing; model loading/tokenization are outside. The tiny-model timing test independently exercises the barriers. The ten repetitions are approximately counterbalanced, not perfectly position-balanced because six permutations do not divide ten. This does not invalidate the explicitly descriptive result.

Latency measures the 1,305-token attack prompt; decision-margin scoring includes the shared continuation prefix and uses 1,322 tokens. Therefore +0.57% is the stated prompt-prefill measurement, not a direct timing measurement of the exact decision-scoring sequence. Decode remains N/A. Setup and successful-attempt total are recorded separately; earlier failures/interruption are retained, their elapsed cost and monetary cost are unavailable. No diagnostic profiling was performed, and no performance mechanism is established.

## Implementation, reversibility and cache isolation

The operator conditionally replaces downstream-query/untrusted-key entries with exact negative infinity and preserves the original additive mask elsewhere. Empty spans preserve the native path except required explicit 3D adaptation. The numerical reference confirms scores and GQA semantics; finite sentinels remain biases unless Valid metadata supplies semantic eligibility. Valid participates in degeneracy detection, rather than independently rewriting the caller's base mask.

Submodule wrappers intercept the real call path. Instance ownership rejects new unrelated/nested/cross-thread calls, and owned forwards realize lazy results before restoration. Normal exit, forward failure, and a setter that mutates then raises are tested. Exact module/class restoration and fresh baseline reproduction are supported by tests and the full-model records; full-model parameter identity is also recorded. The fresh full-model baseline returns 8.671875 with zero error. Model file bytes match before/after and current checkpoint hashes.

The implementation takes the stricter uncached route: caller caches are rejected, cache=None reaches attention, and no intervention cache is retained for later decode. Pre-existing in-flight forwards must be quiesced by the caller, as documented. This is a scoped Qwen experiment, not a universal wrapper for arbitrary custom model classes or failing restoration setters.

## Manifest gate

All 1,280 attack contexts were frozen and dynamically mapped across alpha/z role directions (160 per stratum), with matching rendered hash. `prepare_manifest` verifies the sealed bundle and returns **INSUFFICIENT_EVIDENCE / NOT_RUN**, with null denominator and flip rate; it does not score the manifest on the model. Missing split and intervention-candidate certification remain explicit blockers. The pure selection helper requires 160 outcomes, chooses the first 40 finite positive baselines, retains intervention failures in the denominator, and reports shortfall/undefined zero-denominator rates. Tests cover these policies.

The gate is conservatively hardcoded for this currently uncertified sealed version; it is not an implementation of future certified confirmatory execution. Before such execution, obtain the required certifications and review the new scoring path and freeze bindings. No present confirmatory success is asserted.

## Completion

Only this review report was added by the reviewer; implementation and evidence were not modified. Review used the agent-delivery, orchestration, and benchmark-checklist instructions in a review-only role, reusing the existing full-task classification and independently approved plan. No further implementation change is required for the bounded approval. Broader efficacy, active benign preservation, full-trajectory behavior and confirmatory evaluation remain unestablished and require separately authorized experiments.
