"""
train.py
Trains a TF-IDF + Logistic Regression sentiment classifier and saves the
fitted pipeline to model/sentiment_pipeline.joblib
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

DATA_PATH = "data/sentiment_dataset.csv"
MODEL_PATH = "model/sentiment_pipeline.joblib"


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "sentiment"])
    return df


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
        )),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def main():
    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred, labels=pipeline.classes_))
    print("Classes:", pipeline.classes_)

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
