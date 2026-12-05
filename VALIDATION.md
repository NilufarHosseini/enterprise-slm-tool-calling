# Package validation

Executed in the artifact creation environment (CPU-only checks):

- `PYTHONPATH=src python -m pytest -q -p no:cacheprovider`: **25 passed**.
- `PYTHONPATH=src python -m compileall -q src app.py tests`: passed.
- CLI argument parsing (`train`, `evaluate`, `export` with `--help`): passed.
- Educational notebook code cells: syntax compilation passed.
- Dataset integrity: all 3,120 rows parsed, labels validated, no duplicate question text or IDs, held-out tool schemas excluded from train/validation/test, oracle labels score correctly.

Not executed here: installing Windows CUDA/Unsloth, loading Qwen3.5 weights, real tokenizer/template validation, CUDA forward/backward pass, LoRA training, BF16 baseline or adapted inference, LM Studio API integration, Streamlit browser smoke test, GGUF export. These require the user's actual environment/model weights. No benchmark scores or trained adapter are provided. Start with README's environment and smoke tests.

The dataset is original synthetic content and no actual customer or company data is included. This is a research/demo project, not a production security boundary or general autonomous agent.
