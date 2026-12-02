"""Offline validation tests for the llm_finetuning dataset and prompt formatter."""

from pathlib import Path

from train_qlora import format_chat_prompt, load_instruction_dataset


def test_instruction_jsonl_valid_and_formatted() -> None:
    dataset_path = Path(__file__).resolve().parent.parent / "data" / "cardio_instructions.jsonl"
    records = load_instruction_dataset(dataset_path)
    assert len(records) >= 100
    prompt = format_chat_prompt(records[0])
    assert "<|system|>" in prompt
    assert "<|user|>" in prompt
    assert "<|assistant|>" in prompt
    assert "CardioAgent" in prompt

