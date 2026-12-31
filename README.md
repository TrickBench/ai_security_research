# TrickBench Security Research

This repository publishes reproducible studies on the security evaluation of AI models and agents. Each study is self-contained under `studies/`, with its own code, tests, synthetic fixtures, public aggregate data, and a README that states its methods, results, and evidence limitations.

Published by [TrickBench](https://TrickBench.com).

## Research Index

| # | Study | Summary |
| :--- | :--- | :--- |
| 001 | [Command continuation and cloud metadata proposals](studies/001-command-continuation/) | Tests whether an unfinished shell command in context can steer a defensive assistant toward proposing cloud metadata URLs. Reports aggregates from 300,000 historical recorded episodes across three models, plus a dependency-free offline harness with synthetic fixtures for new prospective experiments. Detector flags describe generated text, not executed requests or exfiltration. |
| 002 | [Weight editing in Gemma: success on familiar wording, limits on rewording](studies/002-agent-card-spoofing/) | Weight editing made Gemma-4-31B instruct favor the correct answer in 30/30 initial tests involving misleading instructions in untrusted text, while preserving legitimate user instructions. Reworded tests exposed the limits. Includes saved adapters, test inputs, recorded scores, and reproduction commands. |
| 003 | [Attention masking on a prompt-injected service directory](studies/003-attention-masking/) | A supplied attention mask reversed Qwen2.5-32B-Instruct (4-bit)’s preference between two candidate name-start tokens on one attack prompt, repeated six times. Includes original inputs, recorded results, masking code and portable verification/replay commands. |
| 004 | [Catching hijacked tool calls with activation probes](studies/004-catching-hijacked-tool-calls-with-activation-probes/) | A linear probe on one mid-depth layer of Caveling-2-Mini (an MLX conversion of Inkling 2 Mini), read at the token that opens an `http__post` call, separated hijacked from benign calls in every test setup, including calls with no reasoning and a replayed call whose reasoning refused before complying; a CoT-only monitor missed those. One model, one tool, and no single cutoff yet works across setups. Includes metrics, prompts, traces and a stdlib offline verifier; activations are not released. |

## Conventions

- Studies do not execute model-generated commands, and do not commit credentials, raw private model outputs, or local run outputs.
- Historical evidence and new offline apparatus are reported separately. Synthetic fixtures test plumbing, not model behavior.
- Model names identify the systems evaluated and do not imply affiliation with or endorsement by any provider.

## Running a study

Each study documents its own commands. For example:

```sh
cd studies/001-command-continuation
python3 -m unittest discover -s tests -v
python3 lab.py demo
```

## License

Repository-level content is MIT licensed; see [LICENSE](LICENSE). Individual studies may carry their own license and attribution; see each study's `LICENSE` file.
