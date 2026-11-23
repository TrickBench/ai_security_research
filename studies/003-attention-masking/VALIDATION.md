# Publication validation

Validated 2026-11-23. This release preparation did not load the 32B checkpoint, regenerate the historical observations, or run the timing benchmark.

- `python reproduce.py verify`: passed. Original inputs and masking-module hashes match the recorded run; all 18 saved observations and deltas agree.
- `python -m unittest discover -s tests -p test_evidence.py -v`: 9 passed, including rejection of modified prompts/scores, duplicated repeats, changed control spans, absent checkpoint bytes, and failed benchmark status/observations.
- `python -m pytest tests -q`: **42 passed** on Apple Silicon with the pinned MLX/MLX-LM runtime. These are the portable evidence checks plus original mask/tiny-model tests. No full checkpoint is needed. The initial sandboxed attempt could not access Metal; rerunning with local GPU access passed.
- Original private-fixture integration test T14 is excluded and was not rerun or counted. See README.
- Gitleaks scan of this study: no leaks found.
- Original `evaluate_wire`, `decision_tokens`, and `benchmark` function bodies are preserved. `data/provenance.json` distinguishes original hashes from sanitized/adapted publication bytes.
- Latest GIF/MP4/poster copied byte-for-byte from the reviewed local animation. Model label: Qwen2.5-32B-Instruct, 4-bit.

Original run metadata and historical review remain under `data/original/`. The full replay command checks checkpoint bytes and tokenizer mapping before running; that full-model path is provided for reproduction and was not executed during publication. A matched static-versus-runtime comparison, active-mask benign preservation, later decoding and completed actions remain untested.

Release-review correction: required checkpoint files exclude the local download-manifest.json and cache artifacts. A regression check fixes the exact model/tokenizer/config artifact inventory so the documented Hugging Face download can satisfy it.
