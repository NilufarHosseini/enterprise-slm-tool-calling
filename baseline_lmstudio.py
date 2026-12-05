
import json
from pathlib import Path
from datetime import datetime

from slm_demo.live import run_live
from slm_demo.metrics import score, summarize


# Configuration
MODEL_ID = "qwen-local"
DATA_PATH = Path("data/validation.jsonl")

OUTPUT_DIR = Path(
    "outputs/lmstudio-baseline-"
    + datetime.now().strftime("%Y%m%d-%H%M%S")
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

SAMPLES_PER_CATEGORY = 3


# 1. Load validation dataset
with DATA_PATH.open(encoding="utf-8") as f:
    dataset = [json.loads(line) for line in f]


# 2. Select balanced evaluation samples
categories = [
    "single",
    "multi",
    "clarify",
    "abstain"
]

samples = []

for category in categories:
    selected = [
        row for row in dataset
        if row["category"] == category
    ][:SAMPLES_PER_CATEGORY]

    samples.extend(selected)

print(f"Evaluation samples: {len(samples)}")


# 3. Run local model inference
results = []

with (OUTPUT_DIR / "predictions.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for i, row in enumerate(samples, start=1):

        print(f"\n[{i}/{len(samples)}]")
        print("Question:", row["question"])

        response = run_live(
            question=row["question"],
            model_id=MODEL_ID,
            tools=row["tools"],
            max_tokens=1024
        )

        # 4. Compare prediction with ground truth
        result = score(
            row,
            response["raw_output"]
        )

        result["latency_s"] = response["latency_s"]
        result["usage"] = response["usage"]

        result["latency_s"] = response["latency_s"]
        result["usage"] = response["usage"]
        result["finish_reason"] = response["finish_reason"]
        result["max_tokens"] = response["max_tokens"]

        results.append(result)

        # 5. Persist individual predictions
        f.write(
            json.dumps(result, ensure_ascii=False)
            + "\n"
        )
        f.flush()

        print("Expected:", row["expected"])
        print("Prediction:", result["prediction"])
        print("Exact match:", result["exact_match"])
        print(
            f"Latency: {result['latency_s']:.2f}s"
        )


# 6. Calculate evaluation metrics
metrics = summarize(results)

summary = {
    "metadata": {
        "model": "Qwen3.5-2B-Q8_0",
        "model_id": MODEL_ID,
        "runtime": "LM Studio",
        "split": "validation",
        "training": "none",
        "samples": len(samples),
        "temperature": 0,
        "max_tokens": 1024,
        "row_ids": [row["id"] for row in samples]
    },
    "metrics": metrics
}


# 7. Save summary
with (OUTPUT_DIR / "summary.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )


print("\n--- BASELINE RESULTS ---")
print(json.dumps(metrics, indent=2))
print("\nResults saved to:", OUTPUT_DIR)

