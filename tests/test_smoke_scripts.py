import inspect
import importlib.util
from pathlib import Path

from yolo_continual_trainer.settings import load_yaml_settings


def load_script_main(script_name: str):
    script_path = Path("scripts") / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_all_expected_config_files_exist() -> None:
    assert Path("configs/data/mdmfr.yaml").exists()
    assert Path("configs/data/coco_retention.yaml").exists()
    assert Path("configs/data/r2ppe.yaml").exists()
    assert Path("configs/train/baseline.yaml").exists()
    assert Path("configs/continual/replay.yaml").exists()


def test_baseline_config_has_required_keys() -> None:
    config = load_yaml_settings("configs/train/baseline.yaml")
    assert {"project", "run_name", "model", "data", "epochs", "imgsz", "batch", "device"} <= set(config)


def test_scripts_accept_optional_config_paths() -> None:
    expected_defaults = {
        load_script_main("inspect_dataset.py"): "configs/data/mdmfr.yaml",
        load_script_main("prepare_dataset.py"): "configs/data/mdmfr.yaml",
        load_script_main("train_baseline.py"): "configs/train/baseline.yaml",
        load_script_main("train_continual.py"): "configs/continual/replay.yaml",
        load_script_main("evaluate_retention.py"): "configs/data/coco_retention.yaml",
    }

    for main_fn, expected_default in expected_defaults.items():
        parameter = inspect.signature(main_fn).parameters["config_path"]
        assert parameter.default == expected_default


def test_r2ppe_data_config_has_required_keys() -> None:
    config = load_yaml_settings("configs/data/r2ppe.yaml")

    assert config["source_type"] == "coco_detection"
    assert config["class_names"] == ["mask", "no_mask"]
    assert config["source_class_groups"] == [
        ["Regular_Mask_Complete_rc", "N95_complete_nc"],
        ["Mask_Absent_ma", "Mask_Incomplete_mi", "N95_Strap_s"],
    ]
