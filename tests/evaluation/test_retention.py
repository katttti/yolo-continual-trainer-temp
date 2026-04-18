import torch

from yolo_continual_trainer.evaluation.retention import compute_feature_drift


def test_compute_feature_drift_returns_zero_for_identical_features() -> None:
    teacher_features = {
        "backbone.2": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "backbone.4": torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
    }
    student_features = {
        "backbone.2": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "backbone.4": torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
    }

    drift = compute_feature_drift(teacher_features, student_features)

    assert drift["backbone.2"] == 0.0
    assert drift["backbone.4"] == 0.0
