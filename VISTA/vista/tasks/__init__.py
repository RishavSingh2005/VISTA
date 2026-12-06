"""Visual task templates, schemas, and deterministic task factory."""

from vista.tasks.factory import VisualTaskFactory, assign_split, recompute_ground_truth
from vista.tasks.templates import DifficultyLevel, TaskCategory, VisualTask

__all__ = [
    "DifficultyLevel",
    "TaskCategory",
    "VisualTask",
    "VisualTaskFactory",
    "assign_split",
    "recompute_ground_truth",
]
