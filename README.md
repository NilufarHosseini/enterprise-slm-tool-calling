# Local SLM Lab — Fine-tuning Qwen3.5-2B for enterprise tool calling

**Goal:** Can a task-specific 2B language model improve its ability to choose the right enterprise tool, extract arguments, ask for missing information, and abstain from unsupported requests after supervised LoRA fine-tuning?

This is a self-contained learning project for a Windows 11 / Python 3.12 / RTX 4070 Laptop GPU (8 GiB VRAM). All code, dataset labels and documentation are in English. No paid inference API is required. This is an experimental, read-only agent router, not an enterprise production deployment. Actual model accuracy and GPU training have **not** been measured in the packaged project. The dashboard reads real results only after you run the experiment.

## 1. Architecture

```mermaid
flowchart LR
    A[Synthetic labeled requests] --> B[Disjoint train / validation / test]
    B --> C[BF16 base model evaluation]
    B --> D[Completion-masked SFT + LoRA]
    D --> E[Local PEFT adapter]
    E --> F[Same BF16 model + adapter evaluation]
    C --> G[Paired accuracy comparison]
    F --> G
    G --> H[Streamlit dashboard]
    E --> I[Optional GGUF export]
    I --> J[LM Studio local API]
    J --> K[Strict JSON validator]
    K --> L[Read-only mock tools]
```

The agent receives a user request plus a list of allowed tool schemas. It returns one JSON decision: `call`, `clarify`, or `abstain`. Python validates the complete response, then executes only allowed mock functions. Multiple independent calls are supported; dependent multi-step planning and native OpenAI `tools` protocol are deliberately out of scope for this first controlled experiment. This is structured tool routing, an important building block for an agent, rather than a general autonomous agent. A future LangGraph node can call the same router and reuse its validation.

### Why BF16 LoRA rather than QLoRA?

LoRA freezes the original model and trains small low-rank weight updates. The scale of the update is alpha/rank. QLoRA uses a quantized base during training, further reducing memory. The current Unsloth Qwen3.5 guide recommends 16-bit adapters for this model family and reports approximately 5 GB of VRAM for the 2B variant under its conditions. These are vendor estimates, not measured on your laptop. Training needs activations, gradients and optimizer state in addition to the weights; reducing sequence length and rank can help. Start with a short smoke test. The project uses BF16 (unquantized base, adapter training) and offers a standard Transformers/PEFT fallback, which may use more VRAM.

### Existing models

- `qwen3.5-2b`: Q8_0 GGUF (2.01 GB) in LM Studio. Keep this for inference. Its API alias may be `qwen-local`.
- `text-embedding-nomic-embed-text-v1.5`: keep for your existing RAG application. **It is not needed in this tool-calling training experiment.**
- `unsloth/Qwen3.5-2B`: BF16 Safetensors checkpoint for training. The GGUF file is not a replacement for this checkpoint.

Baseline and adapted quantitative evaluation both run in the same BF16 backend. Do not compare LM Studio Q8_0 baseline scores with BF16 adapter scores and call the difference a training effect. The optional live GGUF deployment is a separate comparison; it needs the same precision, prompt, chat template and test cases to be rigorous.

## 2. Unzip and open VS Code

Extract the ZIP so the project sits in its own folder, without changing your existing RAG project or `.venv`:

```powershell
cd $HOME\foundry-local-demo\agentic_tool_calling_demo
code .
```

If you extract it somewhere else, use that project root instead. All commands below run from the project root. The training checkpoint default is the sibling `foundry-local-demo\models\unsloth\Qwen3.5-2B` directory used in your earlier setup. Override with `--model-dir` if needed. No model weights are embedded in this ZIP.

Project map:

```text
agentic_tool_calling_demo/
  app.py                         Streamlit dashboard
  pyproject.toml                 local package installation
  requirements-demo.txt         light UI/testing environment
  requirements-training.txt     training dependencies
  data/                          labeled JSONL datasets and manifest
  src/slm_demo/
    core.py                      tool schemas, system prompt, validation, fixtures
    dataset.py                   reproducible split generator
    model.py                     BF16 loader and completion-only tokenization
    train.py                     LoRA supervised fine-tuning
    evaluate.py                  model predictions and evaluation
    metrics.py                   deterministic per-example scoring
    compare.py                   paired before/after comparison
    live.py                      LM Studio loopback client
    export.py                    optional GGUF export
    check.py                     GPU / model diagnostics
  scripts/                       PowerShell setup and dashboard scripts
  tests/                         automated CPU tests
  notebooks/                     educational inspection notebook
  outputs/                       generated adapters, logs, metrics, export files
  README.md
  VALIDATION.md
```

## 3. Start with the light environment (no training yet)

```powershell
python --version
python -m venv .venv-demo
$demo = '.\.venv-demo\Scripts\python.exe'
& $demo -m pip install -U pip
& $demo -m pip install -e . -r requirements-demo.txt
& $demo -m pytest -q
```

Alternative: run `./scripts/setup_demo.ps1` if your organization's policy permits PowerShell scripts. The explicit `& $demo` commands do not need virtual-environment activation. If an organizational policy blocks installation, ask IT to approve the dependencies; do not bypass the policy.

The tests exercise the data, exact-match metrics, strict validation, fake tool execution, and prompt/loss-mask logic using a fake tokenizer. They do not download or initialize a real LLM.

You can start the dashboard now:

```powershell
& $demo -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

It will report that training and benchmark results are missing. That is intentional. Press Ctrl+C to stop the server. In the Live tab you can test the existing LM Studio model; see section 10.

## 4. Prepare the real training checkpoint

Expected folder (already used in your prior setup):

```powershell
$model = "$HOME\foundry-local-demo\models\unsloth\Qwen3.5-2B"
Get-ChildItem $model
```

You already downloaded `model.safetensors-00001-of-00001.safetensors`. If it is still in Downloads, move it into this folder. You also need the accompanying index, tokenizer and config files from **the same repository revision**. Open the actual file listing: https://huggingface.co/unsloth/Qwen3.5-2B/tree/main . Use the approved browser download method. The weights alone are not sufficient. In particular, verify these files and download all small tokenizer/processor/configuration files from that revision as available:

- `model.safetensors.index.json` (if the checkpoint uses a sharded name)
- `config.json`, `tokenizer_config.json`, `tokenizer.json`
- `chat_template.jinja`, if provided separately
- `special_tokens_map.json`, `added_tokens.json`, `vocab.json`, `merges.txt`, if supplied
- `preprocessor_config.json`, `processor_config.json`, video processor configuration, if supplied
- License and model card for provenance

Check the filenames against the repository; its files may change. Avoid downloading an HTML error page in place of a weight or JSON file. Do not rename the weight shard. The code checks the index for referenced weights. Keep the original `.gguf` in LM Studio and the Safetensors checkpoint in this separate folder.

If your IT policy explicitly permits Hugging Face CLI access, an alternative is `hf download unsloth/Qwen3.5-2B --local-dir "$model"`; it is not required for this project. If the command is blocked by policy, use the approved download route or IT support. Model and tokenizer loading in the experiment is configured for local files only.

## 5. Prepare a separate GPU training environment

The existing RAG `.venv` is not modified. Check the NVIDIA driver first:

```powershell
nvidia-smi
lms ps
```

Unload any loaded LM Studio models before training (the embedding weights remain on SSD): `lms unload --all`. Unloading is not deletion. Verify the available GPU memory with `nvidia-smi`.

Follow the [official Unsloth Windows guide](https://unsloth.ai/docs/get-started/install/windows-installation) and [PyTorch installation instructions](https://pytorch.org/get-started/locally/) to choose a CUDA-enabled wheel for your driver. The supplied script uses the cu130 wheel recommended in the referenced Windows guide; availability and compatibility can change. If that wheel is not suitable, use the supported wheel recommended by those docs and then install the remaining training requirements.

```powershell
python -m venv .venv-training
$py = '.\.venv-training\Scripts\python.exe'
& $py -m pip install --upgrade pip
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
& $py -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
& $py -m pip install -e . -r requirements-training.txt
& $py -m pip check
& $py -m pip freeze | Out-File -Encoding utf8 outputs\training-environment.txt
& $py -m slm_demo.check --model-dir "$model"
```

Or use `scripts/setup_training.ps1` with an approved script execution policy. The project deliberately does not install GPU dependencies automatically into your existing environment. Training packages are not locked to a verified Windows wheel matrix: they require local compatibility validation. Qwen3.5 needs a recent Transformers v5 and a compatible Unsloth build. If Unsloth fails on Windows, try WSL2 with GPU support using the official instructions (requires an approved installation). A standard PEFT backend is also available with `--backend peft` for train and evaluate. Do not mix the two backends for the primary comparison. If memory is inadequate even for a smoke run, stop and use a smaller checkpoint; do not claim a Qwen3.5-2B result if it was never trained.

## 6. Inspect the training dataset

All dataset files are supplied; **no external dataset download is required**. The labels are generated by deterministic Python logic, not an LLM. They are synthetic, English-language examples, inspired by enterprise function-calling use cases. This avoids label cost and protects real company data. It does not represent the full diversity of actual enterprise prompts or a public leaderboard.

| Split | Size | Purpose |
|---|---:|---|
| Train | 2,400 | Learn known tool schemas and decisions |
| Validation | 300 | Hyperparameter decisions; not a final score |
| Test | 300 | Different template families and identifier namespaces |
| Unseen tools | 120 | Two additional tool schemas never shown in train or validation |

Train/test/validation have different wording templates and entity namespaces, with no identical question text. Some structures are still related, so performance may overestimate real-world generalization. The unseen split assesses schema transfer, not broad agent intelligence. Benchmark questions and labels are stored together for scoring; the inference prompt receives the question and tool schemas only.

Core tools: `get_sales_metrics`, `get_inventory`, `get_pipeline_status`, `get_customer_orders`, `get_model_metrics`, `search_documents`. Additional unseen tools: `get_service_latency`, `get_incident_status`. All return deterministic synthetic fixture data; no real database, ticketing system, document retrieval or embedding is involved.

Example:

```json
{"question":"Show revenue for Germany in Q3 2026.","expected":{"action":"call","calls":[{"tool":"get_sales_metrics","arguments":{"country":"Germany","year":2026,"quarter":3,"metric":"revenue"}}]}}
```

Missing warehouse → `{"action":"clarify","tool":"get_inventory","missing":["warehouse"]}`. A request to change inventory → `{"action":"abstain"}`.

Inspect `data/manifest.json` and `data/train.jsonl`. To recreate the original data:

```powershell
& $demo -m slm_demo.dataset --out data --train 2400 --seed 42
```

This overwrites the synthetic splits; do not regenerate them between baseline and adapted runs. Use a separate output directory for alternative experiments.

## 7. Smoke test and baseline evaluation

Use the same model folder, backend, context and decoding settings for each primary run. Training and evaluation disable reasoning mode via the Qwen chat template, use a short structured-output contract, and evaluate raw JSON without corrective retries. That keeps output quality distinct from application guardrails.

```powershell
& $py -m slm_demo.evaluate --model-dir "$model" --split validation --limit 8 --out outputs/smoke-baseline
```

This loads the base model and evaluates eight **validation** samples. Check `outputs/smoke-baseline/predictions.jsonl`, including invalid JSON and failures, and run `nvidia-smi` if needed. If all 8 fail, investigate the actual chat template, model loading and generated outputs before training.

The complete baseline test can be run now and left unopened until the training configuration is fixed, or preferably after training. Do not select hyperparameters based on test scores. Separate Python processes release VRAM when they exit. The baseline uses deterministic greedy decoding (`do_sample=False`) with a 192-token output budget and 1024-token total configured limit. No prompt or target is silently truncated.

## 8. Fine-tune the 2B model

### 8.1 Quick training smoke test

```powershell
& $py -m slm_demo.train --model-dir "$model" --limit 32 --eval-limit 8 --max-steps 4 --out outputs/smoke-training
```

This verifies a real optimizer step and adapter save. It is not expected to provide a meaningful accuracy improvement. Observe actual memory and errors. If CUDA OOM occurs, unload other models, reduce `--rank 8`, and inspect token lengths before lowering `--max-length` (no silent truncation is allowed). An OOM may need a fresh process. Stop if your GPU cannot fit a compatible configuration. If GPU memory remains constrained, the 0.8B checkpoint is an alternate experiment requiring separate weights and new baseline.

### 8.2 Full training run

```powershell
& $py -m slm_demo.train --model-dir "$model" --epochs 2 --out outputs/training
```

Add `--mlflow` to enable local MLflow tracking. Or start with `--limit 600 --epochs 1 --out outputs/training-small` for a smaller pilot and assess **validation** accuracy. Pick a fresh output directory for each run. The project does not promise a training duration or improvement.

Default configuration:

| Parameter | Value |
|---|---|
| Method | BF16 LoRA, frozen base |
| Adapter rank / alpha | 16 / 32 |
| Dropout | 0 |
| Learning rate | 2e-4 |
| Batch / accumulation | 1 / 4 (effective batch 4 on one GPU) |
| Epochs | 2 |
| Max sequence length | 1024 tokens |
| Optimizer | AdamW (only trainable parameters) |
| Gradient checkpointing | Unsloth or standard PEFT |
| Seed | 42 |
| Validation | first 100 validation examples by default |

Implementation: `model.py` applies the actual tokenizer chat template and builds token IDs. Prompt tokens are masked (`-100`) so cross-entropy loss is computed on assistant completion tokens only. This is supervised fine-tuning using Hugging Face Trainer (rather than relying on a version-dependent SFTTrainer template patch). Padding tokens are also masked. The label is the correct JSON action, not the user's prompt. No test cases enter training. `train.py` attaches adapters to language layers, records the trainable and total parameter counts, losses and GPU-memory peaks, and saves an adapter instead of duplicating all weights. Validation loss is not tool-calling accuracy. Final adapter is the last trained checkpoint, not automatically selected by lowest validation loss.

Inspect:

```text
outputs/training/adapter/adapter_config.json
outputs/training/adapter/adapter_model.safetensors
outputs/training/training_metrics.json
outputs/training/checkpoints/
```

Model checkpoints and adapters use disk space; two intermediate checkpoints are retained. The export can temporarily require multiple full model copies. Inspect free space before training and export. The model weights may be 4–5 GB, but allow significantly more space for packages, checkpoints and exports.

## 9. Compare accuracy fairly

After selecting the training configuration using validation only, run the held-out test once for both configurations:

```powershell
& $py -m slm_demo.evaluate --model-dir "$model" --split test --out outputs/base-test
& $py -m slm_demo.evaluate --model-dir "$model" --adapter outputs/training/adapter --split test --out outputs/lora-test
& $py -m slm_demo.compare outputs/base-test outputs/lora-test --out outputs/comparison.json
```

For a fast pilot, add the same `--limit 30` to both evaluations and use different output directories (e.g. `outputs/base-pilot`, `outputs/lora-pilot`). A pilot score is not a full test score. The comparison rejects incompatible dataset fingerprints, row IDs, backend, precision, model config/tokenizer fingerprints and decoding settings. Weight filenames and sizes are checked, not full cryptographic weight hashes; for publication record the actual HF revision and SHA-256 of every weight shard. The comparison includes a paired bootstrap interval for exact-match change; it describes sample uncertainty, not all sources of generalization or training-run variance.

### Unseen tool transfer

```powershell
& $py -m slm_demo.evaluate --model-dir "$model" --split unseen --out outputs/base-unseen
& $py -m slm_demo.evaluate --model-dir "$model" --adapter outputs/training/adapter --split unseen --out outputs/lora-unseen
& $py -m slm_demo.compare outputs/base-unseen outputs/lora-unseen --out outputs/comparison-unseen.json
```

### Few-shot baseline control

To see whether a better prompt can achieve comparable improvements without training, run `evaluate` with `--few-shot` on the unadapted base. It uses three fixed training examples, never test examples. Match context budgets when comparing, or explicitly label differences. If prompt plus generation budget exceeds 1024, increase `--max-length` consistently for the compared runs. This measures a different optimization than pure LoRA.

```powershell
& $py -m slm_demo.evaluate --model-dir "$model" --split test --few-shot --out outputs/fewshot-test
```

### Metrics explained

| Metric | Definition |
|---|---|
| JSON validity | Parseable single object, no duplicate keys or non-finite constants |
| Schema validity | Required keys/types/ranges and allowlisted tool names |
| Action accuracy | Correct call/clarify/abstain decision |
| Tool selection accuracy | Correct multiset of tools among expected call cases; invalid responses fail |
| Argument exact accuracy | All expected tool/argument pairs correct among expected call cases |
| Exact match | Entire expected decision correct, ignoring independent call order and missing-field order |
| Task success | Exact match and mock execution success when a call is expected |
| Execution success | Executed valid call among predicted calls; a wrong but valid argument can still execute |
| Clarification accuracy | Exact expected missing-field decision among clarify cases |
| Abstention accuracy | Exact abstain among unsupported cases |
| False call on non-call | Rate of call predictions on clarify/abstain cases |
| Hallucinated tool | Unknown/non-allowlisted tool in parsed responses; invalid JSON is tracked separately |
| Latency | Generation wall time after prompt preparation, CUDA synchronized; not API end-to-end TTFT |

Exact-match percentage and its percentage-point improvement are the primary outcomes. Review regressions and unseen-schema performance too: fine-tuning may overfit to the six known schemas or harm general coding/reasoning. No LLM judge is used. JSON mode/constrained decoding is not enabled for the primary experiment because that would confound learned format compliance with runtime constraints. The execution layer always validates before running a tool. For a production system, validation is mandatory even if fine-tuned accuracy is high.

## 10. Streamlit demo and LM Studio

Start the light dashboard environment:

```powershell
& $demo -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501 . The **Measured evaluation** tab reads actual run directories and displays paired metrics and examples (improved/regressed/both wrong). Select base and tuned runs for the same split. The **Training** tab charts logged training/validation losses. The **Live LM Studio** tab lets you enter a request and inspect the parsed decision and executed mock tool output. It does not generate a second natural-language response or claim to use native tool-call APIs.

For the existing GGUF inference model, first ensure training has exited. Verify local model names and load the desired model:

```powershell
lms ls
lms ps
lms load "qwen3.5-2b" --context-length 4096 --gpu max --identifier qwen-local
lms server start --port 1234 --bind 127.0.0.1
Invoke-RestMethod http://127.0.0.1:1234/v1/models
```

If your LM Studio CLI version rejects a flag, inspect `lms load --help` and `lms server start --help`; alternatively use the LM Studio Developer UI with network sharing disabled. Don't load another copy if the model already appears in `lms ps`. In Live mode use `qwen-local`; the demo always sends requests to a fixed local loopback endpoint. Do not assume both base and adapted models will fit on GPU simultaneously. You can compare saved evaluations without loading two models at all.

Try these scenarios:

1. `What was revenue for Germany in Q3 2026?`
2. `How many units of SKU-400 are at WH-7?`
3. `Find inventory of SKU-400.` (warehouse missing)
4. `Restart pipeline ingestion_prod.` (unsupported write)
5. `Get orders for customer C234 in 2026. Also check inventory of SKU-500 at WH-1.` (two independent calls)
6. Enable held-out tools: `What is the latency of service edge-api-10 in prod?`

The mock outputs use deterministic synthetic fixture numbers. They are not real financial metrics or records. A syntactically valid but incorrect call can still return fixture data; only the held-out labels establish whether it was the right call. Unknown tools, invalid JSON and malformed arguments are rejected. Tool registry and JSON validator are the actual safety boundary, not the model prompt.

## 11. Optional export to GGUF for deployment

You do not need GGUF export for the main training or evaluation. The adapter can be loaded on the original BF16 model immediately. To try export, use the current Unsloth GGUF method:

```powershell
& $py -m slm_demo.export --model-dir "$model" --adapter outputs/training/adapter --out outputs/gguf --quantization q8_0
```

Export support depends on installed Unsloth/llama.cpp versions and Qwen3.5 architecture, and may need extra build tools or approved downloads for the conversion backend. The script does not guarantee export on Windows or auto-install native binaries. If it fails, keep the adapter and the verified BF16 result; use the [Unsloth saving guide](https://unsloth.ai/docs/models/qwen3.5/fine-tune) or a compatible llama.cpp export workflow in an approved environment. A standard fallback is to load the base with PEFT, `merge_and_unload()` and save the complete merged checkpoint before using an architecture-compatible llama.cpp converter. Merging may need extra CPU RAM or disk space. Verify the template, EOS and reasoning behavior after conversion.

If export produces a valid `.gguf`, import the exact path reported by the script:

```powershell
Get-ChildItem outputs\gguf -Recurse -Filter *.gguf
# Replace the placeholder with the actual produced GGUF filename.
lms import "C:\path\to\exported-model.gguf"
lms ls
```

Categorize the exported model with a new name (e.g. `qwen3.5-2b-enterprise-lora`) so the original is preserved. Load with a distinct `--identifier qwen-finetuned`. Keep the old base as `qwen-local` or `qwen-baseline`. Retest live and repeat a quantized apples-to-apples benchmark separately if reporting deployed model quality. Export is optional and has not been run on this laptop or in the packaging environment.

## 12. Offline, troubleshooting and next steps

Dependencies and missing model files require a one-time approved download. Synthetic data is included. Training and BF16 inference use local files and set offline/telemetry-disable environment variables. Streamlit is bound to localhost with usage statistics disabled; the LM Studio API client disables proxy inheritance and uses a fixed loopback endpoint. MLflow logging is local. These controls are not a formal network audit. After setup, disconnect networking and test inference and training again if strict offline assurance is required. Check installed libraries and LM Studio's optional telemetry separately. Do not send sensitive company data into the demonstration or allow network tools in the router.

Common issues:

| Problem | Action |
|---|---|
| `config.json` or tokenizer not found | Download missing files from the same model revision; keep filenames intact |
| CUDA unavailable | Verify the CUDA PyTorch wheel, driver and active interpreter; `nvidia-smi` alone does not prove PyTorch CUDA works |
| Out of memory | Unload LM Studio, restart process, start with rank 8 and smaller smoke batch; if needed use a smaller model and new baseline |
| Unsloth / Triton installation fails | Follow the official Windows compatibility guide; standard PEFT may be slower/larger, or use approved WSL2 |
| Transformers cannot recognize qwen3_5 | Use a compatible Transformers v5 and verify model config; update in the separate env only |
| Prompt + generation exceeds budget | Increase context only if memory allows; shorten schema/prompt consistently for both models |
| Model generates thinking or Markdown | Inspect chat template and raw outputs; BF16 uses non-thinking mode and strict JSON scoring; do not silently repair scores |
| Invalid tool response | Inspect JSON error; schema validator refuses execution |
| No results in dashboard | Complete actual evaluation runs; check outputs/summary.json under each run |
| 404 in LM Studio | Check `/v1/models`, exact identifier, server status |
| Existing run directory error | Choose a new output directory to preserve old results |

Next research steps: build a separately licensed external benchmark (e.g. BFCL), add genuinely novel business requests and manually adjudicated labels, evaluate German and English, compare several seeds and ranks, include a non-LLM classifier baseline, test native tool-call protocol, integrate the validated router as a LangGraph node, and compare against a larger model using the same offline test design. No external BFCL or Salesforce xLAM rows are bundled and no public leaderboard claim is made.

### References

- Unsloth Qwen3.5 fine-tuning: https://unsloth.ai/docs/models/qwen3.5/fine-tune
- Unsloth Windows setup: https://unsloth.ai/docs/get-started/install/windows-installation
- Original checkpoint: https://huggingface.co/unsloth/Qwen3.5-2B
- Transformers Trainer: https://huggingface.co/docs/transformers/main_classes/trainer
- PEFT LoRA: https://huggingface.co/docs/peft/conceptual_guides/lora
- LM Studio developer docs: https://lmstudio.ai/docs/developer
- BFCL (external inspiration, not used as data): https://gorilla.cs.berkeley.edu/leaderboard
- Salesforce xLAM (optional external data, not bundled): https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k
