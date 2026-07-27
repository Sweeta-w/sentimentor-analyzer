import re
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# Download required NLTK resources (added omw-1.4 for lemmatizer stability)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

print(f"Current Directory: {os.getcwd()}")

# Load CSV Dataset
df = pd.read_csv("Twitter_Data.csv")

# Rename columns
df = df.rename(columns={
    "clean_text": "text",
    "category": "label"
})

# Remove missing values
df = df.dropna()

# Map numeric labels to text names
df["label"] = df["label"].map({
    -1.0: "Negative",
     0.0: "Neutral",
     1.0: "Positive"
})

# Filter out any unmapped rows (just in case)
df = df.dropna(subset=["label"])

print("Dataset Loaded Successfully!")
print(df["label"].value_counts())

# ---------------------------------------------------------
# STEP 1: Text Preprocessing Function (Fixed & Safe)
# ---------------------------------------------------------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text) -> str:
    # Fix 1: Ensure text is string type to prevent float/NaN crashes
    text = str(text).lower()
    
    # Remove special characters & numbers
    text = re.sub(r"[^a-z\s]", "", text)
    
    words = text.split()
    
    # Remove stopwords and apply lemmatization
    cleaned_words = [
        lemmatizer.lemmatize(word) for word in words if word not in stop_words
    ]
    
    return " ".join(cleaned_words)

# Apply preprocessing
print("Preprocessing text... Please wait a moment.")
df["clean_text"] = df["text"].apply(preprocess_text)

# ---------------------------------------------------------
# STEP 2: Train-Test Split & Vectorization (TF-IDF)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.20,      # 20% is ideal for 160k dataset
    random_state=42,
    stratify=df["label"]
)

# Convert text to numerical data
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------------------------------------------------
# STEP 3: Model Training & Evaluation
# ---------------------------------------------------------
# Train Multi-Class Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    multi_class="multinomial",
    solver="lbfgs",
    n_jobs=-1  # Uses all CPU cores for faster training
)
model.fit(X_train_tfidf, y_train)

# Predict on test set
y_pred = model.predict(X_test_tfidf)

# F1 Scores
macro_f1 = f1_score(y_test, y_pred, average="macro")
weighted_f1 = f1_score(y_test, y_pred, average="weighted")

print("=" * 60)
print("EVALUATION METRICS & F1-SCORE MATRIX")
print("=" * 60)
print(f"Macro Average F1-Score:    {macro_f1:.4f}")
print(f"Weighted Average F1-Score: {weighted_f1:.4f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------------
# STEP 4: Plot Confusion Matrix & Save Model
# ---------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Sentiment Classification Confusion Matrix")
plt.tight_layout()
plt.show()

# Save trained artifacts
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("Model & Vectorizer saved successfully as .pkl files!")
