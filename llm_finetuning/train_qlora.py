"""QLoRA 4-bit fine-tuning script for CardioAgent-Ops medical LLM adaptation."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class QLoRAConfig:
    """Hyperparameters for 4-bit QLoRA / PEFT fine-tuning."""

    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    dataset_path: Path = Path("data/cardio_instructions.jsonl")
    output_dir: Path = Path("outputs/cardio_qwen_qlora")
    mlflow_tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "cardioagent-llm-qlora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 2
    max_seq_length: int = 1024


def load_instruction_dataset(path: Path) -> list[dict[str, str]]:
    """Load and validate medical JSONL instruction records."""
    if not path.is_file():
        raise FileNotFoundError(f"Instruction dataset not found: {path}")

    records: list[dict[str, str]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        for key in ("instruction", "input", "output"):
            if key not in item or not isinstance(item[key], str) or not item[key].strip():
                raise ValueError(f"Line {idx} missing required non-empty field '{key}'.")
        records.append(item)

    if not records:
        raise ValueError("Instruction dataset is empty.")
    return records


def format_chat_prompt(record: dict[str, str]) -> str:
    """Format a cardiology instruction record into a structured chat prompt."""
    return (
        "<|system|>\n"
        "You are CardioAgent, an evidence-based clinical cardiology assistant.\n"
        "<|user|>\n"
        f"{record['instruction']}\n\n{record['input']}\n"
        "<|assistant|>\n"
        f"{record['output']}"
    )


def run_qlora_training(cfg: QLoRAConfig) -> dict[str, Any]:
    """Run 4-bit QLoRA fine-tuning with PEFT/TRL and MLflow tracking (requires GPU)."""
    import mlflow
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import SFTConfig, SFTTrainer

    records = load_instruction_dataset(cfg.dataset_path)
    formatted = [{"text": format_chat_prompt(rec)} for rec in records]
    dataset = Dataset.from_list(formatted)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
    )

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)

    training_args = SFTConfig(
        output_dir=str(cfg.output_dir),
        per_device_train_batch_size=cfg.batch_size,
        num_train_epochs=cfg.num_epochs,
        learning_rate=cfg.learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        dataset_text_field="text",
        max_length=cfg.max_seq_length,
        report_to=["mlflow"],
    )

    with mlflow.start_run(run_name="qlora_cardio_adaptation"):
        mlflow.log_params(
            {
                "base_model": cfg.base_model,
                "lora_r": cfg.lora_r,
                "lora_alpha": cfg.lora_alpha,
                "num_samples": len(records),
                "num_epochs": cfg.num_epochs,
            }
        )
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            peft_config=lora_config,
            processing_class=tokenizer,
            args=training_args,
        )
        result = trainer.train()
        trainer.save_model(str(cfg.output_dir))
        tokenizer.save_pretrained(str(cfg.output_dir))
        mlflow.log_metric("train_loss", float(result.training_loss))
        mlflow.log_artifacts(str(cfg.output_dir), artifact_path="adapter")
        return {"train_loss": float(result.training_loss), "output_dir": str(cfg.output_dir)}


def main() -> None:
    """CLI entry point for dataset validation or QLoRA GPU fine-tuning."""
    parser = argparse.ArgumentParser(description="CardioAgent-Ops QLoRA Fine-Tuning")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/cardio_instructions.jsonl"),
        help="Path to medical JSONL dataset",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="HuggingFace model ID (use Qwen/Qwen2.5-1.5B-Instruct for 6 GB VRAM)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cardio_qwen_qlora"))
    parser.add_argument("--tracking-uri", default="http://localhost:5000")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--validate-only", action="store_true", help="Validate JSONL without GPU")
    args = parser.parse_args()

    cfg = QLoRAConfig(
        base_model=args.base_model,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        mlflow_tracking_uri=args.tracking_uri,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
    )
    records = load_instruction_dataset(cfg.dataset_path)
    print(f"Validated {len(records)} instruction records from {cfg.dataset_path}.")
    if args.validate_only:
        return
    summary = run_qlora_training(cfg)
    print(f"QLoRA training complete: {summary}")


if __name__ == "__main__":
    main()

