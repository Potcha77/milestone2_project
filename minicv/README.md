# Milestone 2 - End-to-End Supervised Machine Vision Pipeline

This project contains the Milestone 1 `minicv` image-processing package plus a complete Milestone 2 supervised machine-vision pipeline. The Milestone 2 work uses the MiniCV package as the image-processing backend for dataset decoding, preprocessing, augmentation, and feature extraction. NumPy is used for model mathematics and general arrays. PyTorch is used only for the allowed research-paper benchmark model.

## Project structure

```text
milestone2_project/
├─ minicv/                         # Milestone 1 image-processing library
├─ minicv_ml/                      # Milestone 2 ML pipeline package
│  ├─ dataset.py                   # balanced 6-class dataset + annotations/splits
│  ├─ preprocessing.py             # MiniCV read/resize/normalization pipeline
│  ├─ augmentation.py              # training-only augmentation transforms
│  ├─ feature_pool.py              # feature families + concatenated vector
│  ├─ selection.py                 # MRMR feature selection from scratch
│  ├─ metrics.py                   # accuracy, confusion matrix, precision/recall/F1
│  ├─ training_utils.py            # SGD, Adam, LR schedule, logs, checkpoints
│  ├─ viz.py                       # distribution, augmentation, confusion, curves
│  └─ models/
│     ├─ knn.py                    # KNN from scratch + k sweep
│     ├─ softmax.py                # softmax regression from scratch
│     ├─ cnn_numpy.py              # CNN from scratch
│     └─ paper_convnext.py         # PyTorch ConvNeXt-style paper benchmark
├─ demos/
│  ├─ demo_milestone1.py
│  └─ demo_milestone2.py           # full runnable Milestone 2 demo
├─ data/milestone2_shapes/         # generated dataset after running demo
├─ results/milestone2/             # generated figures, CSVs, reports
├─ runs/milestone2/                # logs.csv + best checkpoints
├─ reports/milestone2_report.md    # report text you can paste into Word
└─ pyproject.toml
```

## Install and run in VS Code

Open `milestone2_project` in VS Code, then run:

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install numpy pandas matplotlib
pip install torch            # optional, only for the ConvNeXt paper model
python demos/demo_milestone2.py --quick
```

For a larger run, remove `--quick`:

```bash
python demos/demo_milestone2.py
```

To skip the optional PyTorch paper benchmark:

```bash
python demos/demo_milestone2.py --quick --skip-paper
```

## What the demo produces

After running `demo_milestone2.py`, the important outputs are:

```text
results/milestone2/class_distribution.png
results/milestone2/class_distribution_table.csv
results/milestone2/augmentation_before_after.png
results/milestone2/features_all.csv
results/milestone2/feature_index.csv
results/milestone2/mrmr_selected_features.csv
results/milestone2/knn_k_sweep.csv
results/milestone2/model_comparison.csv
results/milestone2/*/classification_report.csv
results/milestone2/*/confusion_matrix.csv
runs/milestone2/softmax_regression/logs.csv
runs/milestone2/softmax_regression/best_checkpoint.npz
runs/milestone2/softmax_regression/best_checkpoint.json
runs/milestone2/cnn_from_scratch/logs.csv
runs/milestone2/cnn_from_scratch/best_checkpoint.npz
runs/milestone2/cnn_from_scratch/best_checkpoint.json
```

## Dataset

The demo generates a balanced six-class synthetic image dataset:

1. circle
2. square
3. triangle
4. diamond
5. cross
6. ring

Every image has a ground-truth class label in `data/milestone2_shapes/annotations.csv`. The CSV stores `image_id`, `relative_path`, `label`, `class_name`, `split`, `width`, and `height`. The images include controlled intra-class variability: background, noise, lighting, position, object color, rotation, translation, blur, and contrast.

## Preprocessing

Preprocessing is implemented in `minicv_ml/preprocessing.py` using MiniCV functions:

- `read_image`
- `resize`
- `clip_pixels`
- `rgb_to_grayscale` when needed

Model inputs are normalized to `[0, 1]` to stabilize gradient-based training. Feature extraction keeps the MiniCV image convention `[0, 255]` because histogram and HOG descriptors are defined over that range.

## Augmentation

Augmentation is implemented in `minicv_ml/augmentation.py` and is applied only to training rows. The included transforms are:

1. rotation,
2. translation,
3. horizontal flip,
4. brightness/contrast change,
5. Gaussian blur,
6. Gaussian noise,
7. crop-resize.

The demo saves a before/after panel at `results/milestone2/augmentation_before_after.png`.

## Feature extraction and MRMR

The feature vector has 191 dimensions in the quick run. It uses five families:

- intensity statistics,
- 16-bin grayscale histogram,
- Sobel gradient statistics,
- HOG descriptor,
- RGB color moments.

All feature names are saved in `results/milestone2/feature_index.csv`, so selected features can be identified by family and index. MRMR selects the dominant top-K subset and saves it to `results/milestone2/mrmr_selected_features.csv`.

## Models

The project implements:

1. KNN from scratch with Euclidean distance and validation k sweep.
2. Softmax regression from scratch with stable softmax and cross-entropy epsilon clipping.
3. CNN from scratch with Conv2D forward/backward, ReLU, max-pooling forward/backward, flatten, fully connected layer, and softmax loss.
4. Tiny ConvNeXt-style research-paper benchmark in PyTorch.

## Optimizers, safety features, logging, and checkpoints

Softmax regression and the CNN include:

- SGD baseline,
- Adam advanced optimizer,
- step-decay learning-rate scheduler,
- early stopping on validation loss,
- gradient clipping,
- L2 regularization / weight decay,
- mini-batch shuffling each epoch.

Each run saves:

- `logs.csv` with epoch, train loss, validation loss, train accuracy, validation accuracy, and learning rate,
- `best_checkpoint.npz` with model parameters,
- `best_checkpoint.json` with optimizer state and full run configuration.

The checkpoint loader in `training_utils.py` supports continuing training from the saved state.

## Verification results from the included quick run

The checked quick run generated this comparison in `results/milestone2/model_comparison.csv`:

| model | accuracy | macro_f1 | weighted_f1 |
|---|---:|---:|---:|
| knn_from_scratch | 1.0000 | 1.0000 | 1.0000 |
| softmax_regression_from_scratch | 1.0000 | 1.0000 | 1.0000 |
| cnn_from_scratch | 1.0000 | 1.0000 | 1.0000 |
| paper_convnext_tiny_pytorch | 0.5833 | 0.5333 | 0.5333 |

The paper benchmark is intentionally tiny and only trained briefly in `--quick` mode. Its purpose is to satisfy the framework-exception architecture requirement while the main learning focus remains the from-scratch models.

## Math and algorithm notes

### Softmax

For logits `z`, the stable softmax subtracts the row maximum:

```text
p_i = exp(z_i - max(z)) / sum_j exp(z_j - max(z))
```

The loss is multiclass cross-entropy:

```text
L = -mean(log(p_true + epsilon))
```

### KNN

Distance is Euclidean:

```text
d(x, q) = sqrt(sum_i (x_i - q_i)^2)
```

The predicted class is the majority label among the nearest `k` training samples.

### MRMR

MRMR ranks features by high relevance and low redundancy:

```text
score(feature) = relevance(feature, label) - average_redundancy(feature, selected_features)
```

This implementation uses mutual information for relevance and absolute Pearson correlation for redundancy.

### CNN from scratch

The CNN uses:

```text
Conv2D -> ReLU -> 2x2 MaxPool -> Flatten -> Fully Connected -> Softmax
```

The convolution backward pass computes gradients for filters, biases, and the input tensor. Max-pooling backward routes gradients back to the pixels that produced each pooling maximum.

### Evaluation

The held-out test set metrics are computed from scratch:

```text
accuracy = correct / total
precision = TP / (TP + FP)
recall = TP / (TP + FN)
F1 = 2 * precision * recall / (precision + recall)
```

Macro-F1 averages class F1 equally. Weighted-F1 weights class F1 by support.
