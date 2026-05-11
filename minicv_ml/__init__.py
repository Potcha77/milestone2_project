"""Machine-learning pipeline utilities for Milestone 2 built on top of minicv."""

from .dataset import CLASS_NAMES, generate_shape_dataset, load_annotations, split_summary
from .preprocessing import preprocess_image, images_to_array
from .augmentation import augment_training_image, build_augmented_training_rows
from .feature_pool import extract_feature_vector, build_feature_pool
from .selection import mrmr_select
from .metrics import accuracy_score, confusion_matrix, classification_report

__all__ = [
    "CLASS_NAMES",
    "generate_shape_dataset",
    "load_annotations",
    "split_summary",
    "preprocess_image",
    "images_to_array",
    "augment_training_image",
    "build_augmented_training_rows",
    "extract_feature_vector",
    "build_feature_pool",
    "mrmr_select",
    "accuracy_score",
    "confusion_matrix",
    "classification_report",
]
