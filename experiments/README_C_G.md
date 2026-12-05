# Experiments C-G: runbook

Copy the `experiments/` folder into your existing `foundry-local-demo` project root. Do not overwrite any original project files or outputs. Run commands from that root in VS Code PowerShell. Use your existing `.venv` for C/D (OpenAI and httpx already installed). No training until E is saved. The benchmark is synthetic; tools are read-only mock functions.

## C - Thinking on/off, no training

Keep LM Studio running with loaded model ID `qwen-local`.

```powershell
lms ps
python .\experiments\C_nonthinking.py
```

Uses the documented native LM Studio REST endpoint `/api/v1/chat`, with `reasoning` set to `on` and `off`. Checks model capabilities first and uses the same 12 validation rows for both arms. Check `thinking_off_verified` in the OFF summary (all 12 requests report zero reasoning tokens and no nonempty reasoning items). If false, do not claim a non-thinking result. Native API may be unavailable on older versions or for this model; if so, use LM Studio's model inference settings to disable Thinking (if offered), then run:

```powershell
python .\experiments\C_nonthinking.py --ui-off
```

The UI fallback uses the same OpenAI-compatible endpoint as B and also checks zero reasoning token counts. If that is not supported or verified, mark C unavailable and continue. Native REST ON/OFF is a paired comparison within that endpoint, not a pure comparison to B because the endpoint changed. See https://lmstudio.ai/docs/developer/rest/chat and https://lmstudio.ai/docs/developer/rest/list. Known version/model-specific toggle issues: https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1990.

Outputs: `outputs/C-native-on-<timestamp>/`, `C-native-off-<timestamp>/`, `C-comparison-<timestamp>/comparison.json` or `C-ui-off-<timestamp>/`. Each completed arm has predictions.jsonl and summary.json. Native API does not expose a documented finish_reason; it is null, not fabricated.

## D - Few-shot, no training

Restore the original thinking settings used in B (especially after manual UI OFF). Keep the original Q8 model loaded. Uses the same OpenAI-compatible endpoint, temperature 0, 1024 max tokens and 12 validation rows as B. Exactly four demonstrations (single/multi/clarify/abstain) are selected deterministically from train.jsonl, never validation/test. Compare D against B, not C-off, to isolate prompt examples. Verify token stats and unchanged runtime settings.

```powershell
python .\experiments\D_fewshot.py
```

Outputs: `outputs/D-fewshot-<timestamp>/predictions.jsonl`, `summary.json` (including example IDs, token usage, latency and accuracy).

## E - Original BF16 baseline, no training

Complete local Hugging Face model files in `models/unsloth/Qwen3.5-2B/`. Check before installing GPU packages:

```powershell
python -c "from slm_demo.model import check_model, DEFAULT_MODEL; print(check_model(DEFAULT_MODEL))"
```

If files are missing, download only missing config/tokenizer/processor files by an approved method from https://huggingface.co/unsloth/Qwen3.5-2B/tree/main. Do not use GGUF for training. Unload the GGUF model and any other GPU models before BF16 work; `lms ps` to inspect.

```powershell
lms unload qwen-local
.\scripts\setup_training.ps1
$py = '.\.venv-training\Scripts\python.exe'
& $py -m slm_demo.check
& $py .\experiments\E_bf16_baseline.py --smoke
& $py .\experiments\E_bf16_baseline.py
```

The existing setup script installs training dependencies; it has not been tested on your Windows system. See original README for manual installation and fallback. If Unsloth fails, a PEFT backend is available; if you use it, add `--backend peft` consistently to E, train, F and G. If an E run is partial, rename the incomplete directory before restarting. Never overwrite a completed run. Keep dependencies, checkpoint files and settings unchanged between E/F/G. Do not use test or unseen results to tune hyperparameters or prompts; use validation only. Test and unseen baseline results are saved before training.

Outputs: `outputs/E-smoke-<timestamp>/`, `outputs/E-base-test/` (300), `outputs/E-base-unseen/` (120). E/F use existing BF16 `slm_demo.evaluate`: zero-shot, greedy, tokenizer template enable_thinking=False, 1024 context and 192 max_new_tokens. This is separate from the Q8 LM Studio experiments. Do not directly attribute Q8 vs BF16 differences to LoRA. Check smoke outputs for unexpected reasoning text or truncation before locking configuration. If you change context/output limits, use identical flags on every BF16 script and regenerate E before training.

## Training (only after E is complete)

```powershell
& $py .\experiments\train_lora.py --smoke
& $py .\experiments\train_lora.py
```

Training wrapper requires both E baselines and checks dataset hash, complete row IDs, prompt and evaluation settings. Smoke run uses 32 training/8 validation rows, 4 optimizer steps. Full run starts fresh from original base (not the smoke adapter), rank 16, alpha 32, LR 2e-4, microbatch 1, gradient accumulation 4, two epochs and all 2,400 training + 300 validation rows. Existing train.py handles completion-only loss. Output `outputs/F-training/adapter/` and `training_metrics.json`. OOM or dependency errors must be resolved locally before full run. Do not modify adapter after F.

## F - LoRA evaluation

```powershell
& $py .\experiments\F_lora_evaluation.py
```

Loads full adapter and evaluates exactly the E settings, 300 test and 120 unseen rows. Existing comparison code rejects incompatible model-file metadata, prompt, dataset, runtime version and decoding settings; produces paired changes and bootstrap confidence intervals. Existing fingerprint hashes config files, but only records sizes of weights (not cryptographic weight hashes). No test data used for training.

Outputs: `outputs/F-lora-test/`, `outputs/F-lora-unseen/`, `outputs/E-vs-F-test.json`, `outputs/E-vs-F-unseen.json`.

## G - LoRA + guardrails

```powershell
& $py .\experiments\G_guardrails.py
```

Reuses the exact F first-pass predictions. The existing project already validates JSON, schema, allowlist and mock execution. G adds one corrective generation only for syntactically/schema-invalid output. The retry sees the original question/tool schemas and validator error, never expected answer. A valid but semantically wrong output is not retried; invalid retry is blocked. This is validation + retry, not grammar-constrained decoding. Latency is sum of measured first-pass and retry generation latency; excludes orchestration/model loading and is not fresh end-to-end live latency. Keep F results unchanged. Output `outputs/G-guardrails-test/`, `outputs/G-guardrails-unseen/`, `outputs/F-vs-G-test.json`, `outputs/F-vs-G-unseen.json`. Predictions include first-pass raw output, retry count, status and latency. If no schema errors occur, no additional model loads are necessary.

## Validation and limitations

Original 25 unit tests passed in the authoring environment. Additional checks passed for identical 12 IDs, training-only examples, guardrail recovery, rejection, no retry for valid/wrong outputs, token/latency accumulation and Python syntax. Live LM Studio, Windows CUDA, BF16 model load and training have not been run in the authoring environment. No predicted results or adapter files are supplied. Do not treat 12 validation cases as a statistically reliable final accuracy.
