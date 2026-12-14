# ResidualGate

We introduce **ResidualGate**, a selective decision framework that combines capability-based policy enforcement with a lightweight language model while preserving a strict human-review safety floor.

<img width="862" height="699" alt="image" src="https://github.com/user-attachments/assets/0484556a-97cb-4549-968d-e5e27e829d36" />

## Citation

```
@inproceedings{tran2026residualgate,
  title     = {ResidualGate: Trustworthy Selective Decision Making for Multimodal and Tool-Augmented AI Agents},
  author    = {Gia-Nghi Tran, Mai-Khiem Tran and Minh-Triet Tran},
  booktitle = {Proceedings of the 15th International Symposium on Information and Communication Technology (SOICT 2026)},
  year      = {2026},
  publisher = {Springer},
  note      = {Accepted for Oral Presentation, Publication pending}
}
```
## Layout

```
src/agentgate/
  labels.py        # Label / PolicyLabel enums and disposition rules
  compose.py        # tighten / rescue / release_bounded composition rules
  backends/          # pluggable LLM backends (vLLM, HF, OpenAI-compatible)
  camel_bridge/       # integration with the CaMeL agent runtime (engines, replay, synthesis)
  multimodal/         # policy/runner/triage for the multimodal case study
  analysis/           # statistics used to report results (bootstrap, McNemar, Wilson, ...)
tests/                 # pytest suite
data/multimodal/        # DocVQA-based task data for the multimodal case study
```

## Requirements

- Python >= 3.10
- The `camel_bridge` package depends on the external `camel` and `agentdojo` packages, which are not installed by default; some tests require them and will fail without them.

## Running tests

```bash
PYTHONPATH=src pytest tests/
```
