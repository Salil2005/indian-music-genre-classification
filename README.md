# Indian Music Genre Classification

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Salil2005/indian-music-genre-classification/blob/main/MLProject.ipynb)
[![View in nbviewer](https://img.shields.io/badge/render-nbviewer-orange.svg)](https://nbviewer.org/github/Salil2005/indian-music-genre-classification/blob/main/MLProject.ipynb)

A deep learning project that classifies Indian music into five genres using Mel spectrograms and a Convolutional Neural Network (CNN) built with TensorFlow/Keras and `librosa`.

## Genres

The model is trained to classify audio into 5 classes:
- `bollypop`
- `carnatic`
- `ghazal`
- `semiclassical`
- `sufi`

## Pipeline Overview

1. **Audio Conversion**: Converts `.mp3` tracks to `.wav` format using `pydub` and `ffmpeg`.
2. **Audio Chunking & Feature Extraction**: Splits each `.wav` file into 4-second chunks with a 2-second overlap, computes Mel spectrograms with `librosa`, and resizes each spectrogram to `150 x 150 x 1` (producing 11,038 samples).
3. **Train/Test Split**: Splits the dataset 80/20 (`test_size=0.2`, `random_state=42`) into training and validation/test sets (2,208 test samples).
4. **CNN Architecture**: A Keras `Sequential` model with five `Conv2D` + `MaxPool2D` blocks (32, 64, 128, 256, and 512 filters), `Dropout` layers (`0.3` and `0.45`), a `1200`-unit dense layer, and a `5`-unit `softmax` output layer.
5. **Training**: Trained for 10 epochs (`batch_size=32`) using `Adam(learning_rate=0.0001)` and `categorical_crossentropy` loss.
6. **Evaluation**: Evaluates training and validation accuracy/loss, plots learning curves, and generates a classification report and confusion matrix heatmap.

## Results

| Metric | Value |
| --- | --- |
| Training Accuracy | 90.50% (loss: 0.2617) |
| Validation Accuracy | 82.07% (loss: 0.5240) |

### Classification Report (2,208 test samples)

| Genre | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `bollypop` | 0.81 | 0.89 | 0.85 | 438 |
| `carnatic` | 0.86 | 0.92 | 0.89 | 464 |
| `ghazal` | 0.91 | 0.94 | 0.93 | 434 |
| `semiclassical` | 0.69 | 0.66 | 0.68 | 446 |
| `sufi` | 0.82 | 0.68 | 0.74 | 426 |

## Requirements

- Python 3
- `tensorflow`
- `librosa`
- `pydub` and `ffmpeg` (for MP3-to-WAV conversion)
- `numpy`, `matplotlib`, `scikit-learn`, `seaborn`

## Usage

1. Open [MLProject.ipynb](MLProject.ipynb) in Google Colab (or Jupyter).
2. Mount Google Drive and update `data_dir` to point to your dataset folder containing subdirectories for each genre (`bollypop`, `carnatic`, `ghazal`, `semiclassical`, `sufi`).
3. Run the cells sequentially to preprocess audio, train the CNN, and save the trained model (`Trained_model.keras` / `Trained_model.h5`) and training history (`training_hist.json`).
