"""Recognition models for mainline-A experiments."""

from .target import TARGET_CLASS_NAMES, TargetRecognizer, evaluate_target_recognizer, train_target_recognizer

__all__ = [
    "TARGET_CLASS_NAMES",
    "TargetRecognizer",
    "train_target_recognizer",
    "evaluate_target_recognizer",
]
