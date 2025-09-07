# train_model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

def train_and_save(dataset_path="dataset.csv",
                   model_path="chatbot_model.pkl",
                   vect_path="vectorizer.pkl"):
    # Load dataset
    df = pd.read_csv(dataset_path)

    # Vectorize symptoms (using unigrams + bigrams helps)
    vectorizer = TfidfVectorizer(ngram_range=(1,2))
    X = vectorizer.fit_transform(df["symptoms"].astype(str))
    y = df["disease"].astype(str)

    # Train model
    model = LogisticRegression(max_iter=500)
    model.fit(X, y)

    # Save artifacts
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vect_path)
    print(f"Model saved to {model_path}")
    print(f"Vectorizer saved to {vect_path}")

if __name__ == "__main__":
    train_and_save()
