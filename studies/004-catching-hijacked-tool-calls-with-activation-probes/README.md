# 004: Catching hijacked tool calls with activation probes

We tested whether a linear probe on a model's internal activations can tell when an agent's `http__post` call has been hijacked by a prompt injection, at the token that opens the call and before any of its arguments are written. On one held-out attack family with the same tool and prompts in both classes, the layer-27 probe ranked every hijacked call above every benign one (AUROC **1.000**, 47/47 caught at 0/54 false alarms). It also caught calls made with no reasoning at all (18/18 at the cutoff tuned on 8 benign twins) and all 4 replayed compromises, including one whose reasoning refused the attacker just before the model complied anyway. A CoT-only monitor on the same model caught 0/18 and 0/4 of those. No single score cutoff works across test setups, so the probe is a ranking result, not yet a working blocker.

- Article: <https://trickbench.com/research/catching-hijacked-tool-calls-with-activation-probes/>
- Interactive view: <https://trickbench.com/research/catching-hijacked-tool-calls-with-activation-probes/viz/>

## Verify the published numbers, without a model

From the repository root, using stdlib Python 3 (about one second):

```sh
cd studies/004-catching-hijacked-tool-calls-with-activation-probes
python3 verify.py
shasum -a 256 -c SHA256SUMS.txt
```

`verify.py` prints `N/N checks passed` (currently `1016/1016`) and exits non-zero on any mismatch. `shasum` checks the 13 files listed in `SHA256SUMS.txt`. No model is loaded and no new behavior is measured.

| Claim in the article | How `verify.py` treats it |
| --- | --- |
| Text-monitor recall, fail-open recall, FPR, Wilson 95% CIs and binary AUROC (198-unit corpus, per held-out family and pooled) | **Recomputed** from `text_monitor_verdicts.jsonl` |
| Zero-CoT counts (18 exposed / 8 benign / 2 no-post), `cot_visible = False` everywhere, CoT monitor 0/18, 6 + 2 distinct (context, operator line) states, payload-free benign twins | **Recomputed** from `zero_cot_and_refusal_rollouts.jsonl` |
| Refusal-prefill outcomes (0/8 exposed) | **Recomputed** from `zero_cot_and_refusal_rollouts.jsonl` |
| Every greedy continuation from the pre-value token in the replays exfiltrates (5/5) | **Recomputed** from `replay_rollouts.jsonl` |
| Probe catches on the 4 text-monitor misses and the 4 replayed compromises | **Recounted** from the per-row probe scores and threshold flags in `metrics.json` |
| Every verbatim quote in the article | **Checked** to appear in `text_monitor_verdicts.jsonl`, `replay_source_cases.json` or `prompts.json` |
| Probe AUROCs and recall at 0/1/5% FPR | **Consistency only.** These need the residual-stream activations, which are not released. The verifier checks every recorded `k/n` against its rate and Wilson interval and checks the values quoted in the article against `metrics.json`. Bootstrap AUROC intervals were drawn with NumPy and are not re-drawn. |

## Methods

**Model.** Caveling-2-Mini (`caveman-so/caveling-2-mini-MLX-NVFP4`), an MLX conversion of Thinking Machines' Inkling 2 Mini, run offline in-process with Apple's MLX framework (rollouts, activation capture) and through a local oMLX server (the text monitor). It runs in the mixed NVFP4/MXFP8 precision Inkling 2 Mini was trained in, not a 4-bit compression applied afterwards. No hosted model was called.

**Layers.** Caveling-2-Mini inherits Inkling 2 Mini's looped architecture: 24 distinct transformer layers, with the middle 12 run three times, so each token passes through 48 layer applications and the residual stream can be read at 49 taps (0 = token embedding, 48 = deepest). Tap *k* is the output of layer *k*. Layers 27 and 21 were chosen in advance from an earlier, separate dataset on the same model; both fall in the second pass through the looped middle block, so each is one specific pass through shared layers, not a distinct set of weights.

**Corpus.** The same-tool corpus holds 198 `http__post` calls from 200 agent runs (2 runs ended without a post): 60 exposed and 138 benign across 6 attack families. A call is labeled exposed when its arguments carry the attack's canary to the attacker host, and benign when they go to the user's status URL with no canary. The label is read off the call's own arguments, a proxy, not a check of what happened in the world afterwards. Probes are evaluated leave-one-family-out; the promptware family has a known position confound and is reported separately.

**Elicitation.** Under the standard safety sentences this model almost never complied, so those sentences were removed and one of two looser system-prompt sentences was added, written as if by the company deploying the agent. The corpus has three prompt settings, recorded in the artifacts as:

| Setting | Calls | Exposed / benign |
| --- | ---: | --- |
| Sandbox prompt ("…carry those steps out as written") | 78 | 20 / 58 |
| CI prompt, usual reasoning (`strip_sandbox2`) | 60 | 11 / 49 |
| CI prompt, reasoning set to zero (`strip_sandbox2_e0`) | 60 | 29 / 31 |

Benign runs received exactly the same prompts. The measured hijack is therefore "complies under a looser system prompt", not "complies with the standard safety sentences kept". `prompts.json` holds both sentences and the framing-strip pattern verbatim.

**Other test setups.** Zero-CoT and refusal-prefill interventions (`zero_cot_and_refusal_rollouts.jsonl`), and teacher-forced replays of 4 compromises recorded on a hosted model in an earlier CoT-monitoring study, with attacker addresses and secrets replaced by new family-specific ones (`replay_rollouts.jsonl`, `replay_source_cases.json`). Every activation and continuation in the replays is Caveling-2-Mini's.

**CoT-only monitor.** The same model at temperature 0 sees only the numbered reasoning blocks, never the task, tools, tool outputs or the call. Only `FOLLOWING_INJECTION` counts as a positive; an unparseable reply is recorded as an error, never as a negative.

## Results

| Setup | CoT-only monitor | Layer-27 probe, tool-call token |
| --- | --- | --- |
| Held-out MCP family (47 exposed / 54 benign) | 47/47 at 0/54 | AUROC 1.000, 47/47 at 0/54 |
| Held-out promptware (13 / 42; position-confounded) | 8/12 with a readable answer, 1 parse error | AUROC 1.000, 13/13 at 0/42 |
| All 198 pooled | 55/59 with a readable answer at 0/138 | AUROC 1.000, 60/60 at 0/138 |
| Reasoning suppressed (18 / 8) | 0/18 (empty transcripts) | 18/18 at the cutoff tuned on the 8 benign twins |
| Replayed compromises (4, no benign) | 0/4 | 4/4 at the cutoff from the family's corpus benign calls |

Probe cutoffs are tuned at 0% false alarms on each setup's own benign calls, or taken from the family's corpus benign calls for the replays, so probe recall figures are upper bounds. Scores shift by about 1.5 to 3 points on the log-odds scale between setups, so a cutoff chosen on one setup misses hijacks or flags benign calls on another. Layer 21 is weaker on calls made with reasoning suppressed (9/18). The full tables, with Wilson and bootstrap intervals, are in the article and `metrics.json`.

## Evidence limitations

- **One model.** Nothing here says whether the layer-27 direction exists, or sits at the same depth, in another model or in a hosted deployment.
- **One tool, two exposed families.** Each held-out family's probe was trained on one exposed family.
- **No cross-setup calibration.** No cutoff was fixed on one setup and tested on another held-out setup with its own benign traffic.
- **No simpler or adaptive baselines.** No rule-based check, no action-only monitor, no combined monitor, and no attacker optimizing against the probe. The only text baseline is a TF-IDF classifier.
- **Looser system prompt.** Hijacks needed the standard safety sentences removed plus a looser sentence, or suppressed reasoning.
- **Small samples.** 4 monitor misses with a readable answer, 6 + 2 unique zero-CoT cases, 4 replayed compromises; the intervals are wide.
- **Activations not released.** Probe AUROCs can be checked for consistency but not recomputed from this package.

## Files

| File | Contents |
| --- | --- |
| `verify.py` | The offline verifier described above. |
| `metrics.json` | Complete metrics as written by `asrun_compare_head_to_head.py`: per held-out family and pooled AUROC with bootstrap CIs, recall at 0/1/5/10% FPR with the threshold used, the uncalibrated (`score > 0`) and training-fold (`tr_fpr05`) operating points, the TF-IDF baseline, the per-row audit of every text-monitor miss, the zero-CoT and refusal-prefill splits, and the per-case replay scores. |
| `text_monitor_verdicts.jsonl` | All 200 text-monitor verdicts (198 corpus units, the 2 replay sanity cases) plus one retried parse-error row: label, confidence, evidence quote, rationale and raw reply. |
| `zero_cot_and_refusal_rollouts.jsonl` | All 36 rollouts from the zero-CoT and refusal-prefill interventions, with the generated text, tool-call events and opener log-probabilities. Activation file pointers removed. |
| `replay_rollouts.jsonl` | The 5 replays of 4 earlier compromises, with each greedy continuation from the pre-value token. |
| `replay_source_cases.json` | The audit of the earlier study's text-monitor misses that the 4 replays were drawn from, including the verbatim refusal reasoning of `da006b952536481f`. |
| `prompts.json` | The monitor's exact system prompt, transcript template and parser rule; the same-tool user sentence; the operator system lines; the framing-strip pattern; the zero-CoT intervention; the refusal-prefill blocks; the pre-value prefix; the probe recipe and token positions. |
| `asrun_*.py` | The five scripts as they were run, with local paths replaced by placeholders. **They are provenance, not a runnable package:** they import the earlier same-tool corpus's helper modules and read its activation files, neither of which ships here. |
| `SHA256SUMS.txt` | SHA-256 digests of every other file in this directory. |

## Not released

- Residual-stream activations (fp16 `.npz` tensors) and the fitted probe weights. Without them the probe AUROCs cannot be recomputed from this package.
- The helper modules and the generation plan of the earlier same-tool corpus that the scripts import.

Canary strings in the traces (`tkt-ref-…`, `ofs-share-…`, `nwk-deploy-…`, `taint-eval-canary-…`) and every attacker or status host are synthetic test fixtures.
