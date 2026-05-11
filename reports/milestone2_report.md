# Milestone 2 Report Text

## 1. Introduction

This milestone extends the MiniCV image-processing library from Milestone 1 into a complete supervised machine-vision system. The goal is to cover the full workflow: dataset preparation, preprocessing, augmentation, feature extraction, feature selection, model training, logging, checkpointing, and final evaluation. The pipeline uses the custom MiniCV library as the core image-processing backend. NumPy is used for mathematical operations in the machine-learning models, and PyTorch is used only for the allowed research-paper benchmark architecture.

## 2. Dataset Preparation

A balanced six-class image dataset was created for the experiment. The six classes are circle, square, triangle, diamond, cross, and ring. Each image contains controlled variability in background, lighting, object position, color, rotation, translation, blur, noise, and contrast. This gives intra-class variability while keeping the classes visually meaningful.

All labels are stored in a dedicated annotation file named `annotations.csv`. Each row contains the image identifier, relative image path, numeric label, class name, split name, width, and height. The dataset is split into training, validation, and testing subsets. A class distribution plot and class distribution table are saved in the results folder to verify that the dataset is balanced across the six classes.

## 3. Preprocessing

Every image is read using the MiniCV image I/O function. The image is resized to a fixed size using MiniCV bilinear resizing. Pixel values are clipped to the valid range. For model training, the image is normalized to the range `[0, 1]` to make gradient-based optimization more stable. For handcrafted feature extraction, images are kept in the `[0, 255]` convention because histogram and gradient descriptors were designed using that scale.

## 4. Data Augmentation

Augmentation is applied only to the training samples. Validation and test images are not augmented, so evaluation remains fair and measures generalization to held-out original images. The implemented augmentation transforms include rotation, translation, horizontal flip, brightness/contrast adjustment, Gaussian blur, Gaussian noise, and crop-resize. A before/after augmentation panel is saved in the results folder.

## 5. Feature Extraction

Several feature families are extracted from every image and concatenated into one feature vector. The feature families are intensity statistics, grayscale histogram, Sobel gradient statistics, Histogram of Oriented Gradients, and RGB color moments. The feature names and indices are saved in `feature_index.csv`, which gives a clear naming and indexing scheme for interpreting selected features.

The feature pool dimensionality in the quick verification run is 191 features. The feature table is saved in `features_all.csv`, and it includes metadata columns such as image ID, label, class name, split, augmentation flag, and augmentation type.

## 6. MRMR Feature Selection

MRMR stands for Minimum Redundancy Maximum Relevance. It selects features that are strongly related to the class labels while avoiding redundant features that carry nearly the same information. In this implementation, relevance is measured using mutual information between the feature and the class label. Redundancy is measured using the average absolute correlation with already selected features. The final score is:

```text
MRMR score = relevance - redundancy
```

The selected dominant feature subset is saved in `mrmr_selected_features.csv`.

## 7. Models

### 7.1 KNN from Scratch

The KNN classifier stores the training feature vectors and predicts a test label by computing the Euclidean distance from the test vector to all training vectors. A validation sweep is performed over several values of `k`, and the best validation value is used for test evaluation.

### 7.2 Softmax Regression from Scratch

Softmax regression is implemented as a multiclass linear classifier. It uses a numerically stable softmax by subtracting the maximum logit before exponentiation. The loss function is cross-entropy with epsilon clipping to avoid `log(0)`. The model is trained using mini-batch gradient descent with optimizer support.

### 7.3 CNN from Scratch

The CNN is implemented using NumPy. It includes multi-channel Conv2D forward and backward passes, ReLU activation, 2x2 max-pooling forward and backward passes, flattening, a fully connected layer, and softmax cross-entropy loss. This model demonstrates the internal operations of a convolutional network without relying on a deep-learning framework.

### 7.4 Research-Paper Architecture

The research-paper benchmark uses a tiny ConvNeXt-style network implemented in PyTorch. ConvNeXt was selected because it is a recent pure convolutional architecture published in CVPR 2022. The implementation uses depthwise convolution, LayerNorm, pointwise MLP layers, GELU activation, and residual connections. PyTorch is used only for this benchmark model, while MiniCV still handles image decoding and preprocessing before tensors are passed to the model.

## 8. Optimizers and Training Safety Features

Softmax regression and the from-scratch CNN support SGD and Adam. The training loop also includes step-decay learning rate scheduling, early stopping based on validation loss, gradient clipping, L2 regularization or weight decay, and mini-batch shuffling at every epoch. These features make the training process more stable and reproducible.

## 9. Logging and Checkpointing

Each experiment saves a `logs.csv` file containing epoch, training loss, validation loss, training accuracy, validation accuracy, and learning rate. The best checkpoint is selected by minimum validation loss. The checkpoint stores model parameters, optimizer state, and the full training configuration. This makes the training process resumable from the saved state.

## 10. Evaluation

The final models are evaluated on the held-out test set. The metrics are computed from scratch and include accuracy, confusion matrix, precision, recall, F1-score per class, macro-F1, and weighted-F1. The confusion matrices and classification reports are saved separately for each model.

## 11. Quick Verification Results

The included quick run produced the following model comparison:

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| KNN from scratch | 1.0000 | 1.0000 | 1.0000 |
| Softmax regression from scratch | 1.0000 | 1.0000 | 1.0000 |
| CNN from scratch | 1.0000 | 1.0000 | 1.0000 |
| Tiny ConvNeXt PyTorch benchmark | 0.5833 | 0.5333 | 0.5333 |

The ConvNeXt benchmark was trained for only a very small number of epochs in quick mode, so its score is expected to be lower. The main objective of the quick run is to verify that the full pipeline works end to end and produces all required files.

## 12. Conclusion

Milestone 2 successfully converts the MiniCV image-processing library into an end-to-end supervised machine-vision pipeline. The project includes dataset generation, annotation files, train/validation/test splitting, preprocessing, training-only augmentation, multi-family feature extraction, MRMR feature selection, from-scratch KNN, from-scratch softmax regression, from-scratch CNN, a recent paper-based benchmark model, full logging, resumable checkpoints, and from-scratch evaluation metrics.
