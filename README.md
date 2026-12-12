# CNN Image Classification with CIFAR-10

A complete TensorFlow/Keras image-classification assignment project. It trains a CNN from scratch on the public CIFAR-10 dataset.

## Features
- CIFAR-10 dataset downloads automatically on first run.
- Three convolutional blocks, each with Conv2D, ReLU activation and MaxPooling2D.
- Training-time augmentation: horizontal flip, rotation and zoom.
- Batch normalization and dropout regularization.
- Up to 20 epochs (meets the 10-epoch requirement), with early stopping on validation loss and best-weight restoration.
- Test accuracy, precision, recall, F1-score, classification report and confusion matrix.
- Saved model and plots in `artifacts/`.

## Dataset
CIFAR-10 contains 60,000 32x32 colour images across airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. TensorFlow downloads it automatically when training starts. Internet is required for the first download.

## Setup (Windows PowerShell)
Use Python 3.10 or 3.11. Open PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked in the current PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Train and evaluate

```powershell
python -m src.train
```

Training can take several minutes or longer on CPU. Early stopping may end training before 20 epochs when validation loss stops improving; this is intentional. The script creates `artifacts/` with:
- `cnn_cifar10.keras` trained model
- `training_history.png` accuracy/loss curves
- `confusion_matrix.png` test confusion matrix
- `classification_report.txt` precision, recall, F1 and support for every class
- `metrics.json` overall accuracy and macro metrics
- `training_history.json` epoch history

## Predict one image (optional)
After training:

```powershell
python -m src.predict path\to\image.jpg
```

The image is resized to 32x32. Predictions are meaningful only for images belonging to CIFAR-10's ten categories.

## Project structure

```text
CNN_Image_Classification/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── evaluate.py
│   ├── train.py
│   └── predict.py
├── artifacts/             # generated after training
├── requirements.txt
├── .gitignore
└── README.md
```

## Architecture
Input -> rescaling and augmentation -> Conv2D(32)/BatchNorm/ReLU/MaxPool -> Conv2D(64)/BatchNorm/ReLU/MaxPool -> Conv2D(128)/BatchNorm/ReLU/MaxPool -> Flatten -> Dense(128, ReLU) -> Dropout(0.4) -> Dense(10, Softmax).

## Assignment notes
The CNN is implemented from scratch, without a pretrained network. Validation data is separated from training data; the test set is held out for final evaluation. Augmentation is part of the model and is active only during training. Do not claim an accuracy value until you run the training script and inspect `artifacts/metrics.json`; results vary with environment and training.

## Troubleshooting
- For TensorFlow installation issues, use Python 3.10/3.11 in a fresh virtual environment.
- If memory is limited, change `BATCH_SIZE` from 64 to 32 in `src/config.py`.
- First run needs internet to download CIFAR-10.
