# src/train_model.py

import os
import numpy as np
import librosa
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

from features import extract_features

DATA_DIR = "../data/raw"
MODEL_PATH = "../models/acoustic_svm.pkl"
SR = 16000

CLASSES = ["normal", "siren", "scream", "impact", "other"]

def load_dataset():
    X = []
    y = []

    for label in CLASSES:
        class_dir = os.path.join(DATA_DIR, label)
        if not os.path.isdir(class_dir):
            continue

        for fname in os.listdir(class_dir):
            if not fname.lower().endswith(".wav"):
                continue

            fpath = os.path.join(class_dir, fname)
            audio, sr = librosa.load(fpath, sr=SR, mono=True)
            # Use full file OR chunk into segments
            feat = extract_features(audio, sr)
            X.append(feat)
            y.append(label)

    return np.array(X), np.array(y)

def main():
    X, y = load_dataset()
    print("Dataset:", X.shape, y.shape)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=True))
    ])

    pipe.fit(X, y)

    # Optional: quick sanity check
    y_pred = pipe.predict(X)
    print(classification_report(y, y_pred))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
