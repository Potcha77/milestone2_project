# Milestone 2 Requirement Checklist

| Requirement | Implemented in | Output/evidence |
|---|---|---|
| Dataset with minimum 6 classes | `minicv_ml/dataset.py` | `data/milestone2_shapes/annotations.csv` |
| Balanced class distribution plot | `minicv_ml/viz.py` | `results/milestone2/class_distribution.png` |
| Ground-truth annotation file | `generate_shape_dataset()` | `data/milestone2_shapes/annotations.csv` |
| Train/validation/test split | `generate_shape_dataset()` | `split` column in annotation CSV |
| Fixed-size resizing | `minicv_ml/preprocessing.py` | used by features and model loaders |
| Normalization | `preprocess_image(normalize="unit")` | documented in README/report |
| At least 5 augmentations | `minicv_ml/augmentation.py` | rotation, translation, flip, brightness/contrast, blur, noise, crop |
| Augment train only | `build_augmented_training_rows()` | `results/milestone2/annotations_with_augmented_train.csv` |
| Before/after augmentation panel | `plot_augmentation_panel()` | `results/milestone2/augmentation_before_after.png` |
| Minimum 3 feature families | `minicv_ml/feature_pool.py` | intensity, histogram, gradient, HOG, color moments |
| Concatenated feature vector | `build_feature_pool()` | `results/milestone2/features_all.csv` |
| Clear feature naming/indexing | `feature_index.csv` | `results/milestone2/feature_index.csv` |
| MRMR top-K feature selection | `minicv_ml/selection.py` | `results/milestone2/mrmr_selected_features.csv` |
| KNN from scratch | `minicv_ml/models/knn.py` | `results/milestone2/knn_k_sweep.csv` |
| Softmax regression from scratch | `minicv_ml/models/softmax.py` | `runs/milestone2/softmax_regression/logs.csv` |
| CNN from scratch | `minicv_ml/models/cnn_numpy.py` | `runs/milestone2/cnn_from_scratch/logs.csv` |
| Paper architecture model | `minicv_ml/models/paper_convnext.py` | `runs/milestone2/paper_convnext_tiny/logs.csv` |
| SGD + advanced optimizer | `minicv_ml/training_utils.py` | `SGDOptimizer`, `AdamOptimizer` |
| LR schedule | `StepLRScheduler` | training logs show `learning_rate` |
| Early stopping | `train_softmax_regression()`, `train_cnn()` | config/checkpoint JSON |
| Gradient clipping | `clip_gradients()` and PyTorch clipping | training code |
| L2/weight decay | `training_utils.py`, training configs | checkpoint JSON |
| Mini-batch shuffling | training functions | training code |
| logs.csv | training functions | `runs/milestone2/*/logs.csv` |
| Best checkpoint | training functions | `runs/milestone2/*/best_checkpoint.*` |
| Accuracy/confusion/precision/recall/F1 | `minicv_ml/metrics.py` | model subfolders under `results/milestone2/` |
| Model comparison | demo script | `results/milestone2/model_comparison.csv` |
| Math/algorithm notes | README and report | `README.md`, `reports/milestone2_report.md` |
