"""Offline tests for QLoRA merge input and output validation."""

from pathlib import Path

import pytest

from merge_qlora import merge_adapter


def test_merge_requires_adapter_weights(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="adapter_config.json"):
        merge_adapter(tmp_path / "adapter", tmp_path / "merged")


def test_merge_refuses_nonempty_output_directory(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
    output_dir = tmp_path / "merged"
    output_dir.mkdir()
    (output_dir / "keep.txt").write_text("existing output", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not empty"):
        merge_adapter(adapter_dir, output_dir)
