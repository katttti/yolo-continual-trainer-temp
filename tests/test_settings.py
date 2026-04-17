from pathlib import Path

import pytest

from yolo_continual_trainer.settings import load_yaml_settings


def test_load_yaml_settings_reads_nested_mapping(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "model:\n"
        "  name: yolo11n.pt\n"
        "training:\n"
        "  epochs: 10\n",
        encoding="utf-8",
    )

    settings = load_yaml_settings(config_path)

    assert settings["model"]["name"] == "yolo11n.pt"
    assert settings["training"]["epochs"] == 10


def test_load_yaml_settings_rejects_non_mapping_root(tmp_path: Path) -> None:
    config_path = tmp_path / "bad.yaml"
    config_path.write_text("- just\n- a\n- list\n", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML root must be a mapping"):
        load_yaml_settings(config_path)


def test_load_yaml_settings_rejects_empty_file(tmp_path: Path) -> None:
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="YAML root must be a mapping"):
        load_yaml_settings(config_path)


def test_load_yaml_settings_rejects_missing_file(tmp_path: Path) -> None:
    config_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_yaml_settings(config_path)
