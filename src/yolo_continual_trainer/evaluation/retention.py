import json
from pathlib import Path

import torch
import torch.nn.functional as F


def compute_feature_drift(
    teacher_features: dict[str, torch.Tensor],
    student_features: dict[str, torch.Tensor],
) -> dict[str, float]:
    drift: dict[str, float] = {}
    for layer_name, teacher_tensor in teacher_features.items():
        student_tensor = student_features[layer_name]
        teacher_flat = teacher_tensor.reshape(teacher_tensor.shape[0], -1)
        student_flat = student_tensor.reshape(student_tensor.shape[0], -1)
        cosine = F.cosine_similarity(teacher_flat, student_flat, dim=1).mean().item()
        drift[layer_name] = round(1.0 - cosine, 6)
    return drift


def write_retention_summary(output_path: Path, metrics: dict[str, float]) -> None:
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
