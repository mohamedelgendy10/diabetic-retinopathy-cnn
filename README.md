# Diabetic Retinopathy Severity Classification (CNN)

A convolutional neural network, built with TensorFlow/Keras, that grades diabetic retinopathy from retinal fundus photographs into 5 severity levels. This was my graduation-project experiment on medical imaging.

## Problem

Diabetic retinopathy (DR) is a leading cause of vision loss. Grading severity from a fundus photo is a 5-class problem:

| Label | Meaning |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

## Dataset

- 3,662 labelled retinal images (`train.csv`: `id_code`, `diagnosis` 0 to 4). The file layout matches the public Kaggle APTOS 2019 Blindness Detection data.
- The class distribution is heavily imbalanced: roughly 1,800 images are class 0, about 1,000 are class 2, and only a few hundred each are classes 1, 3 and 4 (see the histogram in the notebook).
- The images are not included in this repository. Download the dataset yourself and put the images in `data/train_images_2/`.
- The 1,928-image `test.csv` has no labels, so it is not used for evaluation.

## Approach

1. Read each image, convert BGR to RGB, resize to 224x224 and scale pixels to [0, 1].
2. One-hot encode the 5 labels.
3. Split the 3,662 labelled images: 75% train+validation, 25% test (916 images); then 15% of the train part for validation. Fixed `random_state=42`.
4. Custom CNN: 5 blocks of Conv2D + MaxPooling + BatchNormalization (32, 64, 64, 96, 32 filters), then Dropout(0.2), Flatten, Dense(128) and a 5-way softmax.
5. Train with RMSprop and categorical cross-entropy, batch size 32, 20 epochs. Keep the checkpoint with the best validation accuracy.

## Results

Numbers below come straight from the notebook outputs.

| Metric | Value |
|---|---|
| Held-out test accuracy (916 images) | **73.4%** |
| Macro F1 (test) | **0.447** |
| Final-epoch training accuracy | 97.1% |
| Best validation accuracy | 75.7% (epoch 11) |

What this means:

- The training accuracy (up to about 97%) is much higher than the validation and test accuracy (about 72 to 76%). The model overfits. Do not read the training accuracy as the model's real performance.
- Macro F1 is low because the data is imbalanced. The model is good at class 0, fair at class 2, and weak on the rare classes 1, 3 and 4 (see the confusion matrix below).
- In the notebook's confusion matrix the axis labels are swapped: rows are the predicted class and columns are the true class.

Confusion matrix on the 916 test images (rows = predicted class, columns = true class):

| Predicted \ True | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 439 | 15 | 22 | 6 | 12 |
| 1 | 6 | 42 | 41 | 8 | 13 |
| 2 | 5 | 24 | 184 | 26 | 53 |
| 3 | 0 | 0 | 5 | 3 | 2 |
| 4 | 0 | 0 | 5 | 1 | 4 |

The plots (class histogram, training curves, confusion matrix) are in the notebook outputs.

## Next steps

- Class weighting or oversampling for the rare classes.
- Data augmentation and stronger regularisation to reduce overfitting.
- Transfer learning (for example EfficientNet or ResNet) and preprocessing for fundus images.
- Report quadratic weighted kappa, the usual metric for this task.

## How to run

```bash
pip install -r requirements.txt
# put train.csv, test.csv and train_images_2/ inside a data/ folder
jupyter notebook diabetic_retinopathy_cnn.ipynb
```

The notebook was run locally. Sample retinal images were removed from the saved outputs, so the notebook shows only plots and metrics.

## Files

- `diabetic_retinopathy_cnn.ipynb`: the full notebook with outputs
- `requirements.txt`: Python dependencies

## Author

Mohamed Rezk. [LinkedIn](https://www.linkedin.com/in/mohamed-rezk-elgendy)
