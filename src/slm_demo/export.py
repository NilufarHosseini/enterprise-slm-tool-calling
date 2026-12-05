
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", default="outputs/export")
    parser.add_argument("--quantization", default="q8_0")

    args = parser.parse_args()

    from unsloth import FastModel
    import torch

    adapter_path = Path(args.adapter).resolve()
    output_path = Path(args.out).resolve()

    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Adapter configuration not found: {adapter_path}"
        )

    print(f"Loading LoRA adapter: {adapter_path}")

    model, processor = FastModel.from_pretrained(
        model_name=str(adapter_path),
        max_seq_length=1024,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_8bit=False,
    )

    print(f"Exporting model to: {output_path}")
    print(f"Quantization: {args.quantization}")

    model.save_pretrained_gguf(
        str(output_path),
        processor,
        quantization_method=args.quantization,
    )

    print("GGUF export completed.")


if __name__ == "__main__":
    main()
