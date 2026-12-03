"""Merge a trained QLoRA adapter into its base model for Ollama import."""

import argparse
from pathlib import Path


def merge_adapter(adapter_dir: Path, output_dir: Path) -> None:
    """Load the adapter's configured base model and save a merged model."""
    required_files = ("adapter_config.json", "adapter_model.safetensors")
    missing = [name for name in required_files if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Adapter directory is missing required files: {', '.join(missing)}"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    import torch
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_dir,
        dtype=torch.float16,
        device_map="auto",
        use_kernels=False,
    )
    merged_model = model.merge_and_unload(safe_merge=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size="2GB",
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    tokenizer.save_pretrained(output_dir)


def main() -> None:
    """Merge a QLoRA adapter into a standalone Hugging Face model directory."""
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=project_dir / "outputs" / "cardio_qwen_qlora",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "outputs" / "cardio_qwen_merged",
    )
    args = parser.parse_args()
    merge_adapter(args.adapter_dir, args.output_dir)
    print(f"Merged model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
