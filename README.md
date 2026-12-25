# gtzan-music-genre-classifier
Multi-class music genre classifier across 10 GTZAN genres using TensorFlow/Keras MLPs, Librosa audio features, baseline comparisons, regularization, and random search. • Topics (tags): machine-learning, deep-learning, tensorflow, keras, gtzan, music-genre-classification, audio-classification, python, scikit-learn

markdown
# Music Genre Classification with Neural Networks (GTZAN)

An end-to-end deep learning pipeline built with **TensorFlow/Keras**, **scikit-learn**, and **pandas** that classifies 30-second music tracks into 10 genres using extracted audio features from the GTZAN dataset [0.1.2].

## Dataset
* **Source:** [GTZAN Dataset – Music Genre Classification (Kaggle)](https://kaggle.com) (`features_30_sec.csv`) [0.1.2]
* **Size:** 1,000 tracks (100 per genre), 30 seconds each [0.1.2]
* **Classes (10):** `blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock` [0.1.2]
* **Features:** Spectral (chroma, spectral centroid, bandwidth, rolloff), rhythmic (tempo, zero-crossing rate), timbral (MFCC means/variances), and clip length, plus engineered features (`spectral_contrast_ratio`, `mfcc_std`, `mfcc_range`, and `brightness_ratio` when matching columns exist) [0.1.2].

## Pipeline Overview
1. **EDA & Preprocessing:** Checks missing values, class balance, and feature correlations (`|r| > 0.9`); applies a stratified **70% train / 15% validation / 15% test** split and fits `MinMaxScaler` on the training set only [0.1.2].
2. **Baselines:** Benchmarks Majority Class, Logistic Regression, Random Forest (`n_estimators=100`), and a baseline MLP (`128 -> 64 -> 10`) [0.1.2].
3. **Architecture Search:** Evaluates 7 feedforward architectures varying depth, width, and activation (`relu` vs. `tanh`) [0.1.2].
4. **Regularization & Optimizers:** Compares no regularization, L2 (`1e-3`), Dropout (`0.3`), and L2 (`1e-4`) + Dropout (`0.3`), followed by `SGD`, `SGD` with momentum (`0.9`), `RMSprop`, and `Adam` [0.1.2].
5. **Hyperparameter Tuning:** Runs a 20-trial random search across learning rate (`1e-4` to `5e-3`), batch size (`16`, `32`, `64`), and dropout (`0.1` to `0.4`) [0.1.2].
6. **Final Evaluation & Interpretability:** Retrains the top configuration on the combined train + validation sets, evaluates on the held-out test set (~75% accuracy noted in script conclusions), and computes permutation feature importance (`n_repeats=10`) [0.1.2].

## Project Structure
```text
├── music_genre_classifier.py
├── requirements.txt
├── .gitignore
├── README.md
└── Data/
    └── features_30_sec.csv   # Download from Kaggle (not tracked in Git)
├── README.md
└── Data/
    └── features_30_sec.csv   # Download from Kaggle (not tracked in Git)
